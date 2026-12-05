import pytest
from helpers import answer, call

from skill_agent import model as m
from skill_agent.agent import SUBAGENT_SPEC
from skill_agent.model import AnthropicModel, Message, MissingKeyError, OpenAIModel, build_model
from skill_agent.tools import TOOL_SPECS

TOOLS = TOOL_SPECS + [SUBAGENT_SPEC]
HISTORY = [
    Message("user", "check it"),
    call("activate_skill", "c1", name="invoice-check"),
    Message("tool", "# Invoice check", call_id="c1"),
]


@pytest.fixture
def env(monkeypatch):
    for var in ("TENSORUP_PROVIDER", "TENSORUP_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_blank_env_values_fall_back_to_defaults(env):
    env.setenv("TENSORUP_PROVIDER", "")
    env.setenv("TENSORUP_MODEL", "")
    env.setenv("OPENAI_API_KEY", "sk-test")
    built = build_model()
    assert isinstance(built, OpenAIModel)
    assert built.model == m.DEFAULT_OPENAI_MODEL


def test_anthropic_provider(env):
    env.setenv("TENSORUP_PROVIDER", "anthropic")
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    built = build_model()
    assert isinstance(built, AnthropicModel)
    assert built.model == m.DEFAULT_ANTHROPIC_MODEL


def test_missing_key_says_where_to_get_one(env):
    with pytest.raises(MissingKeyError, match="OPENAI_API_KEY.*platform.openai.com"):
        build_model()


def test_unknown_provider(env):
    env.setenv("TENSORUP_PROVIDER", "mistral")
    with pytest.raises(ValueError, match="openai or anthropic"):
        build_model()


def test_openai_request_uses_responses_function_tools():
    request = OpenAIModel("gpt-6-luna").build_request("sys", HISTORY, TOOLS)
    assert request["instructions"] == "sys"
    assert [t["name"] for t in request["tools"]] == [
        "activate_skill",
        "read_skill_file",
        "run_skill_script",
        "run_subagent",
    ]
    assert all(t["type"] == "function" and "parameters" in t for t in request["tools"])
    assert request["input"][0] == {"role": "user", "content": "check it"}
    assert request["input"][-1] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": "# Invoice check",
    }
    assert "reasoning_effort" not in request and "messages" not in request


def test_openai_replays_raw_output_items():
    raw = (
        {"type": "reasoning", "id": "r1", "encrypted_content": "e"},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "activate_skill",
            "arguments": '{"name": "invoice-check"}',
        },
    )
    history = [HISTORY[0], Message("assistant", raw=raw), HISTORY[2]]
    request = OpenAIModel("gpt-6-luna").build_request("sys", history, TOOLS)
    assert request["input"][1:3] == list(raw)


def test_anthropic_request_shape():
    history = [*HISTORY[:2], Message("tool", "a", call_id="c1"), answer("done")]
    two_calls = Message(
        "assistant", tool_calls=(*call("x", "c2").tool_calls, *call("y", "c3").tool_calls)
    )
    history += [
        Message("user", "again"),
        two_calls,
        Message("tool", "1", call_id="c2"),
        Message("tool", "2", call_id="c3"),
    ]
    request = AnthropicModel("claude-haiku-5-5").build_request("sys", history, TOOLS)
    assert request["system"] == "sys"
    assert all(set(t) == {"name", "description", "input_schema"} for t in request["tools"])
    msgs = request["messages"]
    assert msgs[1]["content"] == [
        {
            "type": "tool_use",
            "id": "c1",
            "name": "activate_skill",
            "input": {"name": "invoice-check"},
        }
    ]
    assert msgs[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "a"}],
    }
    assert [b["tool_use_id"] for b in msgs[-1]["content"]] == ["c2", "c3"]  # one user turn
    assert [x["role"] for x in msgs] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]


def test_live_run_refused_without_flag(env, capsys):
    from skill_agent.__main__ import main

    env.delenv("TENSORUP_LIVE", raising=False)
    env.setattr(m, "load_env", lambda: None)
    env.setattr("skill_agent.__main__.load_env", lambda: None)
    assert main(["check"]) == 2
    assert "TENSORUP_LIVE=1" in capsys.readouterr().out
