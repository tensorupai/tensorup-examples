"""One general agent loop. Domain knowledge arrives as skills; some skills run as subagents."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from .catalog import SkillCatalog, SkillNotFound
from .model import Message, Model, ToolCall
from .tools import TOOL_SPECS, SkillTools, ToolError

log = logging.getLogger(__name__)

SYSTEM = """You are a general-purpose agent. You have no domain knowledge of your own.
When a task matches a skill below, activate it and follow its instructions exactly.

Skills:
{catalog}"""

SUBAGENT_SPEC = {
    "name": "run_subagent",
    "description": "Run a skill marked (runs as subagent) in a fresh context; returns its output.",
    "parameters": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "input": {"type": "string"}},
        "required": ["name", "input"],
    },
}


class StepBudgetExceeded(RuntimeError):
    pass


@dataclass
class AgentResult:
    answer: str
    steps: int
    activated: list[str] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        model: Model,
        catalog: SkillCatalog,
        max_steps: int = 8,
        catalog_budget_chars: int = 8000,
        allow_subagents: bool = True,
    ) -> None:
        self.model = model
        self.catalog = catalog
        self.tools = SkillTools(catalog)
        self.max_steps = max_steps
        self.allow_subagents = allow_subagents
        listing, _ = catalog.render(catalog_budget_chars)
        self.system = SYSTEM.format(catalog=listing)
        self.specs = TOOL_SPECS + ([SUBAGENT_SPEC] if allow_subagents else [])

    def run(self, task: str) -> AgentResult:
        messages = [Message("user", task)]
        for step in range(1, self.max_steps + 1):
            reply = self.model.complete(self.system, messages, self.specs)
            messages.append(reply)
            if not reply.tool_calls:
                return AgentResult(reply.text, step, list(self.tools.activated))
            for call in reply.tool_calls:
                messages.append(Message("tool", self.dispatch(call), call_id=call.id))
        raise StepBudgetExceeded(f"no answer after {self.max_steps} model calls")

    def dispatch(self, call: ToolCall) -> str:
        log.info("tool %s %s", call.name, call.arguments)
        args = call.arguments
        try:
            if call.name == "run_subagent" and self.allow_subagents:
                return self.run_subagent(args["name"], args["input"])
            if call.name == "activate_skill":
                return self.tools.activate_skill(args["name"])
            if call.name == "read_skill_file":
                return self.tools.read_skill_file(args["name"], args["path"])
            if call.name == "run_skill_script":
                return self.tools.run_skill_script(args["name"], args["script"], args["args"])
            return f"error: unknown tool {call.name!r}"
        except (ToolError, SkillNotFound, KeyError, TypeError) as exc:
            return f"error: {exc}"

    def run_subagent(self, name: str, task_input: str) -> str:
        """A fresh context holding only this skill. The parent sees only the returned output."""
        skill = self.catalog.get(name)
        if not skill.runs_as_subagent:
            raise ToolError(f"{name!r} runs inline: call activate_skill")
        inline = replace(skill, metadata={})  # inside the child it is an ordinary, loaded skill
        child = Agent(self.model, SkillCatalog([inline]), self.max_steps, allow_subagents=False)
        child.tools.activated.append(name)
        child.system += f"\n\nActive skill {name}:\n{skill.instructions()}"
        try:
            result = child.run(task_input)
        except StepBudgetExceeded as exc:
            raise ToolError(f"subagent {name!r}: {exc}") from None
        log.info("subagent %s finished in %d steps", name, result.steps)
        return result.answer
