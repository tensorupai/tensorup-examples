"""One model interface: FakeModel for tests, OpenAI (Responses API) and Anthropic for live runs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
KEY_HELP = {
    "openai": ("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com -> API Keys"),
}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    role: str  # "user" | "assistant" | "tool"
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    call_id: str = ""  # tool results: the call they answer
    raw: tuple[Any, ...] = ()  # assistant: provider output items to replay (OpenAI reasoning)


class Model(Protocol):
    def complete(self, system: str, messages: list[Message], tools: list[dict]) -> Message: ...


@dataclass
class FakeModel:
    """Replays scripted assistant turns and records every request it receives."""

    turns: list[Message]
    requests: list[tuple[str, list[Message]]] = field(default_factory=list)

    def complete(self, system: str, messages: list[Message], tools: list[dict]) -> Message:
        self.requests.append((system, list(messages)))
        if not self.turns:
            raise RuntimeError("FakeModel ran out of scripted turns")
        return self.turns.pop(0)


class OpenAIModel:
    def __init__(self, model: str, client: Any = None) -> None:
        self.model = model
        self.client = client

    def build_request(self, system: str, messages: list[Message], tools: list[dict]) -> dict:
        items: list[Any] = []
        for m in messages:
            if m.role == "user":
                items.append({"role": "user", "content": m.text})
            elif m.role == "tool":
                items.append(
                    {"type": "function_call_output", "call_id": m.call_id, "output": m.text}
                )
            elif m.raw:
                items.extend(m.raw)
            else:
                items.append({"role": "assistant", "content": m.text})
        return {
            "model": self.model,
            "instructions": system,
            "input": items,
            "tools": [{"type": "function", **t, "strict": False} for t in tools],
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }

    def complete(self, system: str, messages: list[Message], tools: list[dict]) -> Message:
        response = self.client.responses.create(**self.build_request(system, messages, tools))
        calls = tuple(
            ToolCall(item.call_id, item.name, json.loads(item.arguments or "{}"))
            for item in response.output
            if item.type == "function_call"
        )
        raw = tuple(item.model_dump(exclude_none=True) for item in response.output)
        return Message("assistant", response.output_text or "", calls, raw=raw)


class AnthropicModel:
    def __init__(self, model: str, client: Any = None, max_tokens: int = 2048) -> None:
        self.model = model
        self.client = client
        self.max_tokens = max_tokens

    def build_request(self, system: str, messages: list[Message], tools: list[dict]) -> dict:
        out: list[dict] = []
        for m in messages:
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.call_id, "content": m.text}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)  # one user turn holds all results
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.role == "user":
                out.append({"role": "user", "content": m.text})
            else:
                blocks: list[dict] = [{"type": "text", "text": m.text}] if m.text else []
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m.tool_calls
                ]
                out.append({"role": "assistant", "content": blocks})
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": out,
            "tools": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ],
        }

    def complete(self, system: str, messages: list[Message], tools: list[dict]) -> Message:
        response = self.client.messages.create(**self.build_request(system, messages, tools))
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = tuple(
            ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"
        )
        return Message("assistant", text, calls)


class MissingKeyError(RuntimeError):
    pass


def load_env() -> None:
    load_dotenv(Path(__file__).parents[2] / ".env")


def build_model() -> Model:
    provider = os.environ.get("TENSORUP_PROVIDER") or "openai"
    if provider not in KEY_HELP:
        raise ValueError(f"TENSORUP_PROVIDER must be openai or anthropic, got {provider!r}")
    variable, where = KEY_HELP[provider]
    key = os.environ.get(variable)
    if not key:
        raise MissingKeyError(f"Set {variable} in code/.env or your shell. Get a key at {where}.")
    if provider == "anthropic":
        import anthropic

        model = os.environ.get("TENSORUP_MODEL") or DEFAULT_ANTHROPIC_MODEL
        return AnthropicModel(model, anthropic.Anthropic(api_key=key, timeout=60, max_retries=2))
    import openai

    model = os.environ.get("TENSORUP_MODEL") or DEFAULT_OPENAI_MODEL
    return OpenAIModel(model, openai.OpenAI(api_key=key, timeout=60, max_retries=2))
