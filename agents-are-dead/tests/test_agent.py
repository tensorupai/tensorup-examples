import pytest
from helpers import INVOICE_BAD, SKILLS, answer, call

from skill_agent.agent import Agent, StepBudgetExceeded
from skill_agent.catalog import SkillCatalog
from skill_agent.model import FakeModel

LOG = "14:02 deploy v2.3.1\n14:04 checkout 5xx 38%\n14:11 rollback\n14:13 checkout 5xx 0.2%"


def agent(*turns, **kwargs):
    model = FakeModel(list(turns))
    return Agent(model, SkillCatalog.scan(SKILLS), **kwargs), model


def test_inline_skill_loads_in_three_steps():
    a, model = agent(
        call("activate_skill", name="invoice-check"),
        call(
            "run_skill_script", name="invoice-check", script="check_totals.py", args=[INVOICE_BAD]
        ),
        answer("total: expected 71.96, found 71.97"),
    )
    result = a.run(f"Check this invoice: {INVOICE_BAD}")
    assert result.answer == "total: expected 71.96, found 71.97"
    assert (result.steps, result.activated) == (3, ["invoice-check"])

    first_system, first_messages = model.requests[0]
    assert "invoice-check: Checks the arithmetic" in first_system  # level 1 only
    assert "# Invoice check" not in first_system + str(first_messages)
    _, last_messages = model.requests[2]
    assert last_messages[2].text.startswith("# Invoice check")  # level 2 after activation
    assert '"field": "total"' in last_messages[4].text  # level 3: script output


def test_subagent_context_is_isolated_from_the_parent():
    a, model = agent(
        call("run_subagent", name="incident-summary", input=LOG),
        call("read_skill_file", name="incident-summary", path="references/severity.md"),
        answer("Severity: SEV1\nImpact: checkout failed\nTimeline:\n- 14:02 deploy"),
        answer("Here is the summary: Severity: SEV1"),
    )
    result = a.run(f"Summarise this incident:\n{LOG}")
    assert result.answer.startswith("Here is the summary")

    child_system, child_messages = model.requests[1]
    assert "# Incident summary" in child_system  # the child starts with the skill loaded
    assert child_messages[0].text == LOG  # and sees only the input, not the parent's task
    assert "run_subagent" not in str(child_messages)

    parent_system, parent_messages = model.requests[3]
    parent_context = parent_system + "".join(m.text for m in parent_messages)
    assert "Severity: SEV1" in parent_context
    assert "# Incident summary" not in parent_context
    assert "SEV2 | Core flow degraded" not in parent_context  # reference file stayed in child


def test_child_cannot_spawn_subagents():
    a, model = agent(
        call("run_subagent", name="incident-summary", input=LOG),
        call("run_subagent", "c2", name="incident-summary", input=LOG),
        answer("done"),
        answer("parent done"),
    )
    a.run("summarise")
    _, child_messages = model.requests[2]
    assert child_messages[-1].text == "error: unknown tool 'run_subagent'"


def test_inline_skill_rejected_as_subagent():
    a, model = agent(call("run_subagent", name="invoice-check", input="{}"), answer("ok"))
    a.run("check")
    assert (
        model.requests[1][1][-1].text == "error: 'invoice-check' runs inline: call activate_skill"
    )


def test_tool_errors_go_back_to_the_model():
    a, model = agent(
        call("activate_skill", name="tax-filing"),
        call("run_skill_script", name="invoice-check", script="check_totals.py", args=[]),
        call("delete_everything"),
        call("activate_skill"),
        answer("gave up"),
    )
    assert a.run("file my taxes").answer == "gave up"
    results = [m.text for m in model.requests[4][1] if m.role == "tool"]
    assert results == [
        "error: 'tax-filing'",
        "error: activate skill 'invoice-check' before using its files",
        "error: unknown tool 'delete_everything'",
        "error: 'name'",
    ]


def test_step_budget_stops_a_looping_agent():
    turns = [call("activate_skill", f"c{i}", name="invoice-check") for i in range(5)]
    a, _ = agent(*turns, max_steps=4)
    with pytest.raises(StepBudgetExceeded, match="4 model calls"):
        a.run("loop")


def test_subagent_budget_failure_is_reported_to_the_parent():
    loop = [
        call("read_skill_file", f"c{i}", name="incident-summary", path="references/severity.md")
        for i in range(2)
    ]
    a, model = agent(
        call("run_subagent", name="incident-summary", input=LOG),
        *loop,
        answer("sorry"),
        max_steps=2,
    )
    assert a.run("summarise").answer == "sorry"
    assert "subagent 'incident-summary': no answer after 2" in model.requests[-1][1][-1].text
