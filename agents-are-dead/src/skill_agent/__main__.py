"""Live run: TENSORUP_LIVE=1 uv run python -m skill_agent "<task>"."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from .agent import Agent, StepBudgetExceeded
from .catalog import SkillCatalog
from .model import MissingKeyError, build_model, load_env

SKILLS = Path(__file__).parents[2] / "skills"


def main(argv: list[str]) -> int:
    load_env()
    if len(argv) != 1:
        print('usage: python -m skill_agent "<task>"')
        return 2
    if os.environ.get("TENSORUP_LIVE") != "1":
        print("Live runs call a paid API. Set TENSORUP_LIVE=1 to run.")
        return 2
    try:
        model = build_model()
    except (MissingKeyError, ValueError) as exc:
        print(exc)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    agent = Agent(model, SkillCatalog.scan(SKILLS))
    try:
        result = agent.run(argv[0])
    except StepBudgetExceeded as exc:
        print(exc)
        return 1
    print(f"\n{result.answer}\n\n[{result.steps} steps, skills loaded: {result.activated}]")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
