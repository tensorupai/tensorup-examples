"""Level 1 of progressive disclosure: find skills, validate frontmatter, render the catalogue."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")  # Agent Skills spec: lowercase, single hyphens
MAX_NAME = 64
MAX_DESCRIPTION = 1024
DEFAULT_BUDGET_CHARS = 8000  # Codex's fallback when the context window is unknown


class SkillError(ValueError):
    """A skill folder that does not follow the Agent Skills spec."""


class SkillNotFound(KeyError):
    pass


def split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        raise SkillError("SKILL.md must start with YAML frontmatter")
    head, sep, body = text[4:].partition("\n---")
    if not sep:
        raise SkillError("SKILL.md frontmatter is not closed with ---")
    meta = yaml.safe_load(head) or {}
    if not isinstance(meta, dict):
        raise SkillError("frontmatter must be a mapping")
    return meta, body.lstrip("-").lstrip("\n")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    root: Path
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def runs_as_subagent(self) -> bool:
        # `execution` is this sample's own key inside the spec's free-form `metadata` map.
        return self.metadata.get("execution") == "subagent"

    def instructions(self) -> str:
        """Level 2: the SKILL.md body, read only when the skill is activated."""
        return split_frontmatter((self.root / "SKILL.md").read_text())[1]


def parse_skill(folder: Path) -> Skill:
    path = folder / "SKILL.md"
    if not path.is_file():
        raise SkillError(f"{folder.name}: no SKILL.md")
    meta, _ = split_frontmatter(path.read_text())
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not 1 <= len(name) <= MAX_NAME or not NAME_RE.match(name):
        raise SkillError(f"{folder.name}: invalid name {name!r}")
    if name != folder.name:
        raise SkillError(f"{folder.name}: name {name!r} does not match its folder")
    if not isinstance(description, str) or not 1 <= len(description) <= MAX_DESCRIPTION:
        raise SkillError(f"{name}: description must be 1-{MAX_DESCRIPTION} characters")
    metadata = meta.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise SkillError(f"{name}: metadata must be a mapping")
    return Skill(name, description.strip(), folder, {str(k): str(v) for k, v in metadata.items()})


class SkillCatalog:
    def __init__(self, skills: list[Skill], rejected: dict[str, str] | None = None) -> None:
        self._skills = {s.name: s for s in skills}
        self.rejected = rejected or {}

    @classmethod
    def scan(cls, root: Path) -> SkillCatalog:
        """One bad skill is logged and skipped; it never stops the agent from starting."""
        skills, rejected = [], {}
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            try:
                skills.append(parse_skill(folder))
            except (SkillError, yaml.YAMLError) as exc:
                rejected[folder.name] = str(exc)
                log.warning("skill rejected: %s", exc)
        return cls(skills, rejected)

    def get(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError:
            raise SkillNotFound(name) from None

    def names(self) -> list[str]:
        return list(self._skills)

    def render(self, budget_chars: int = DEFAULT_BUDGET_CHARS) -> tuple[str, list[str]]:
        """Every name stays listed; descriptions are shortened evenly to fit the budget."""

        def line(s: Skill, desc: str) -> str:
            mode = " (runs as subagent)" if s.runs_as_subagent else ""
            return f"- {s.name}{mode}: {desc}"

        skills = list(self._skills.values())
        full = [line(s, s.description) for s in skills]
        if sum(len(x) + 1 for x in full) <= budget_chars:
            return "\n".join(full), []
        fixed = sum(len(line(s, "")) + 1 for s in skills)
        per_skill = max((budget_chars - fixed) // max(len(skills), 1) - 1, 0)
        lines, truncated = [], []
        for s in skills:
            desc = s.description
            if len(desc) > per_skill:
                desc = desc[:per_skill] + "…"
                truncated.append(s.name)
            lines.append(line(s, desc))
        log.warning("catalogue over %d chars: truncated %s", budget_chars, truncated)
        return "\n".join(lines), truncated
