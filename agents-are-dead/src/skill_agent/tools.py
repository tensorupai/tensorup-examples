"""Levels 2 and 3: the tools the agent uses to load a skill, read its files and run its scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath

from .catalog import SkillCatalog

TOOL_SPECS = [
    {
        "name": "activate_skill",
        "description": "Load the full instructions of a skill from the catalogue.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "read_skill_file",
        "description": "Read a file in an activated skill, by path relative to the skill folder.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "path": {"type": "string"}},
            "required": ["name", "path"],
        },
    },
    {
        "name": "run_skill_script",
        "description": "Run a Python script from an activated skill's scripts/ folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "script": {"type": "string", "description": "file name inside scripts/"},
                "args": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "script", "args"],
        },
    },
]


class ToolError(Exception):
    """Returned to the model as the tool result, so it can correct the call."""


def _inside(root: Path, relative: str) -> Path:
    rel = PurePosixPath(relative)
    if not relative or rel.is_absolute() or relative.startswith("//") or ".." in rel.parts:
        raise ToolError(f"path must be relative to the skill folder: {relative!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ToolError(f"no such file in skill: {relative!r}")
    return path


class SkillTools:
    def __init__(
        self,
        catalog: SkillCatalog,
        timeout_s: float = 10.0,
        max_output_chars: int = 4000,
        max_file_chars: int = 20000,
        max_arg_chars: int = 20000,
    ) -> None:
        self.catalog = catalog
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self.max_file_chars = max_file_chars
        self.max_arg_chars = max_arg_chars
        self.activated: list[str] = []

    def _active(self, name: str) -> Path:
        if name not in self.activated:
            raise ToolError(f"activate skill {name!r} before using its files")
        return self.catalog.get(name).root

    def activate_skill(self, name: str) -> str:
        skill = self.catalog.get(name)
        if skill.runs_as_subagent:
            raise ToolError(f"{name!r} runs as a subagent: call run_subagent(name, input)")
        if name not in self.activated:
            self.activated.append(name)
        return skill.instructions()

    def read_skill_file(self, name: str, path: str) -> str:
        text = _inside(self._active(name), path).read_text()
        if len(text) > self.max_file_chars:
            return text[: self.max_file_chars] + "\n[truncated]"
        return text

    def run_skill_script(self, name: str, script: str, args: list[str]) -> str:
        """Only the script's output enters the context, never its code."""
        root = self._active(name)
        if "/" in script or "\\" in script or not script.endswith(".py"):
            raise ToolError("script must be a .py file directly inside scripts/")
        path = _inside(root, f"scripts/{script}")
        if sum(len(a) for a in args) > self.max_arg_chars:
            raise ToolError("script arguments too long")
        try:
            done = subprocess.run(
                [sys.executable, str(path), *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"{script} timed out after {self.timeout_s}s") from None
        output = (done.stdout + done.stderr)[: self.max_output_chars]
        return f"exit {done.returncode}\n{output}"
