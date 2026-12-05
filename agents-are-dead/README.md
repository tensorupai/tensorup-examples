# Agents Are Dead: Build One Agent and Ship Each Domain as a Skill

Companion code for "Agents Are Dead: Build One Agent and Ship Each Domain as a Skill" (<https://tensorup.ai/posts/agents-are-dead>). It implements one general agent loop (`Agent`) that loads domain expertise from [Agent Skills](https://agentskills.io) folders in three steps: a budgeted catalogue of names and descriptions (`SkillCatalog`), the full `SKILL.md` on activation (`activate_skill`), and files and scripts on demand (`read_skill_file`, `run_skill_script`). A skill marked `metadata: {execution: subagent}` runs in a fresh context through `run_subagent`.

## What it shows

`SkillCatalog` validates each `SKILL.md` against the spec's rules and keeps the catalogue under a character budget by shortening descriptions, never by dropping names. `SkillTools` keeps file reads inside the skill folder, runs only scripts in `scripts/`, with a timeout and an output cap, and returns the script's output without its code. `Agent.run_subagent` gives a skill its own context: the parent sees the answer, never the skill's instructions or reference files. The tests cover each of these, plus the step budget and the failure modes the post names.

The `execution` key is this sample's own convention inside the spec's free-form `metadata` map; it is not part of the Agent Skills spec.

## Run the tests (no API key needed)

Requires [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`). It installs Python 3.11+ itself if needed.

```bash
git clone https://github.com/tensorupai/tensorup-examples
cd tensorup-examples/agents-are-dead
uv sync
uv run pytest -q
```

The tests use `FakeModel`, a scripted stand-in for the model, so they run offline and never call a provider.

## Run it live

Copy `.env.example` to `.env` and fill in one key:

| Provider | Variable | Where to get it |
| --- | --- | --- |
| OpenAI (default) | `OPENAI_API_KEY` | https://platform.openai.com/api-keys |
| Anthropic | `ANTHROPIC_API_KEY` | https://console.anthropic.com → API Keys |

Then:

```bash
TENSORUP_LIVE=1 uv run python -m skill_agent 'Check this invoice: {"lines": [{"qty": 3, "unit_price": "19.99", "total": "59.97"}], "subtotal": "59.97", "tax_rate": "0.2", "tax": "12.00", "total": "71.97"}'
TENSORUP_LIVE=1 TENSORUP_PROVIDER=anthropic uv run python -m skill_agent "Summarise this incident: 14:02 deploy v2.3.1; 14:04 checkout 5xx rate 38%; 14:11 rollback to v2.3.0; 14:13 checkout 5xx rate 0.2%"
```

`TENSORUP_LIVE=1` is required for any real call; without it the program exits with a message instead of spending money. `TENSORUP_MODEL` overrides the default model (`DEFAULT_OPENAI_MODEL` / `DEFAULT_ANTHROPIC_MODEL`). OpenAI calls go through the Responses API.

## Layout

```
skills/
  invoice-check/      SKILL.md + scripts/check_totals.py (runs inline)
  incident-summary/   SKILL.md + references/severity.md (runs as a subagent)
src/skill_agent/
  catalog.py    level 1: find, validate and render the skill catalogue within a budget
  tools.py      levels 2-3: activate_skill, read_skill_file, run_skill_script
  agent.py      the agent loop, step budget and run_subagent
  model.py      FakeModel and the OpenAI and Anthropic implementations behind one interface
  __main__.py   live entry point
tests/
```

Dependencies are pinned in `pyproject.toml` and `uv.lock`; `uv sync` reproduces the exact environment the post was tested with.
