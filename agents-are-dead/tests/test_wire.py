"""The real SDK clients, with a fake HTTP transport: checks endpoint, body and parsing offline."""

import json

import anthropic
import httpx2 as httpx
import openai
from helpers import call

from skill_agent.agent import SUBAGENT_SPEC
from skill_agent.model import AnthropicModel, Message, OpenAIModel
from skill_agent.tools import TOOL_SPECS

TOOLS = TOOL_SPECS + [SUBAGENT_SPEC]
HISTORY = [
    Message("user", "check it"),
    call("activate_skill", "c1", name="invoice-check"),
    Message("tool", "# Invoice check", call_id="c1"),
]


def transport(sent: list[httpx.Request], body: dict) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_openai_hits_responses_endpoint_and_parses_a_tool_call():
    sent: list[httpx.Request] = []
    body = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "c2",
                "name": "run_skill_script",
                "arguments": '{"name": "invoice-check", "script": "check_totals.py", "args": []}',
                "status": "completed",
            },
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    client = openai.OpenAI(api_key="sk-test", http_client=transport(sent, body), max_retries=0)
    reply = OpenAIModel("gpt-6-luna", client).complete("sys", HISTORY, TOOLS)

    assert sent[0].url.path == "/v1/responses"
    payload = json.loads(sent[0].content)
    assert payload["model"] == "gpt-6-luna"
    assert {t["type"] for t in payload["tools"]} == {"function"}
    assert "reasoning_effort" not in payload and "messages" not in payload
    assert reply.tool_calls[0].name == "run_skill_script"
    assert reply.tool_calls[0].arguments["script"] == "check_totals.py"
    assert reply.raw[0]["type"] == "reasoning"  # replayed on the next request


def test_anthropic_hits_messages_endpoint_and_parses_a_tool_call():
    sent: list[httpx.Request] = []
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [
            {"type": "text", "text": "Running the check."},
            {"type": "tool_use", "id": "t2", "name": "activate_skill", "input": {"name": "x"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    client = anthropic.Anthropic(api_key="k", http_client=transport(sent, body), max_retries=0)
    reply = AnthropicModel("claude-haiku-5-5", client).complete("sys", HISTORY, TOOLS)

    assert sent[0].url.path == "/v1/messages"
    payload = json.loads(sent[0].content)
    assert payload["tools"][0]["input_schema"]["required"] == ["name"]
    assert payload["messages"][-1]["content"][0]["type"] == "tool_result"
    assert reply.text == "Running the check."
    assert reply.tool_calls[0].id == "t2"
