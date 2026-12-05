import json

import pytest
from helpers import INVOICE_BAD, INVOICE_OK, SKILLS, make_skill

from skill_agent.catalog import SkillCatalog
from skill_agent.tools import SkillTools, ToolError


@pytest.fixture
def tools():
    return SkillTools(SkillCatalog.scan(SKILLS))


def test_files_need_activation_first(tools):
    with pytest.raises(ToolError, match="activate skill"):
        tools.run_skill_script("invoice-check", "check_totals.py", [INVOICE_OK])


def test_script_output_enters_context_not_its_code(tools):
    tools.activate_skill("invoice-check")
    out = tools.run_skill_script("invoice-check", "check_totals.py", [INVOICE_OK])
    assert out.startswith("exit 0\n")
    assert json.loads(out.split("\n", 1)[1]) == {"ok": True, "mismatches": []}
    assert "def check" not in out


def test_script_finds_the_wrong_total(tools):
    tools.activate_skill("invoice-check")
    out = tools.run_skill_script("invoice-check", "check_totals.py", [INVOICE_BAD])
    result = json.loads(out.split("\n", 1)[1])
    assert result["mismatches"] == [{"field": "total", "expected": "71.96", "found": "71.97"}]


def test_subagent_skill_cannot_be_activated_inline(tools):
    with pytest.raises(ToolError, match="run_subagent"):
        tools.activate_skill("incident-summary")


@pytest.mark.parametrize(
    "path", ["../invoice-check/SKILL.md", "/etc/passwd", "//evil.example/x", "", "missing.md"]
)
def test_file_reads_stay_inside_the_skill(tmp_path, path):
    make_skill(tmp_path, "notes", "name: notes\ndescription: Notes.", files={"a.md": "A"})
    tools = SkillTools(SkillCatalog.scan(tmp_path))
    tools.activate_skill("notes")
    assert tools.read_skill_file("notes", "a.md") == "A"
    with pytest.raises(ToolError):
        tools.read_skill_file("notes", path)


@pytest.mark.parametrize("script", ["../SKILL.md", "sub/x.py", "run.sh", "missing.py"])
def test_only_python_files_in_scripts_run(tools, script):
    tools.activate_skill("invoice-check")
    with pytest.raises(ToolError):
        tools.run_skill_script("invoice-check", script, [])


def test_script_timeout_and_output_cap(tmp_path):
    make_skill(
        tmp_path,
        "slow",
        "name: slow\ndescription: Slow.",
        files={
            "scripts/sleep.py": "import time\ntime.sleep(5)\n",
            "scripts/loud.py": "print('x' * 10000)\n",
        },
    )
    tools = SkillTools(SkillCatalog.scan(tmp_path), timeout_s=0.5, max_output_chars=100)
    tools.activate_skill("slow")
    with pytest.raises(ToolError, match="timed out"):
        tools.run_skill_script("slow", "sleep.py", [])
    assert len(tools.run_skill_script("slow", "loud.py", [])) <= len("exit 0\n") + 100


def test_oversized_arguments_rejected(tools):
    tools.activate_skill("invoice-check")
    with pytest.raises(ToolError, match="too long"):
        tools.run_skill_script("invoice-check", "check_totals.py", ["x" * 20001])
