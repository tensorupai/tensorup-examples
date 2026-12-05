# tensorup-examples

Runnable code for posts on [TensorUp](https://tensorup.ai). Each folder is one post's sample: a self-contained Python project with its own pinned dependencies and offline tests.

| Sample | What it shows | Post |
| --- | --- | --- |
| [prompt-is-a-layered-program](prompt-is-a-layered-program/) | A prompt kept as six provider-neutral layers, compiled per model by `compile_request()` and a `ModelProfile`, sent through LiteLLM, with the output contract checked again by Pydantic | [A Prompt Is a Layered Program](https://tensorup.ai/posts/prompt-is-a-layered-program) |
| [why-agents-loop-forever](why-agents-loop-forever/) | A Strands Agents planner/executor split where a deterministic `GoalCheck` reviews system state after each executor run and reports only to the planner, while `NoProgressGuard` and `Limits` bound the executor's tool loop | [Why Your Agent Loops Forever](https://tensorup.ai/posts/why-agents-loop-forever) |
| [five-agent-control-flow-patterns](five-agent-control-flow-patterns/) | Five Strands Agents control-flow patterns over one fake web shop: a single `Agent` loop, a `Router` that validates its label, a `GraphBuilder` checkout with deterministic `FunctionNode` steps, a `PlannerExecutor` with a fresh executor per step, and a supervisor with typed handoff tools | [How to Choose an Agent Control Flow Pattern](https://tensorup.ai/posts/five-agent-control-flow-patterns) |
| [evals-before-features](evals-before-features/) | Eval-first development for a Strands harness support agent: cases written before the prompt, scored by Strands Evals with deterministic `ToolPolicy` and `CitesSource` checks on a fake model and four LLM judges on a live one, repeated trials, and a per-evaluator threshold `gate()` | [Evals Before Features](https://tensorup.ai/posts/evals-before-features) |
| [agents-are-dead](agents-are-dead/) | One general agent that loads domain expertise from Agent Skills folders in three levels: a budgeted `SkillCatalog` of names and descriptions, `activate_skill()` for the `SKILL.md` body, and `read_skill_file()` / `run_skill_script()` for files and script output, with `run_subagent()` giving a skill with a clear input and output its own context | [Agents Are Dead](https://tensorup.ai/posts/agents-are-dead) |

## Run a sample

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.11+ itself if needed.

```bash
git clone https://github.com/tensorupai/tensorup-examples
cd tensorup-examples/<sample>
uv sync
uv run pytest -q
```

The tests run offline with a fake model and never call a provider. Each sample's README explains how to run it live; a real call always needs `TENSORUP_LIVE=1` and your own API key.

## License

MIT, see [LICENSE](LICENSE).
