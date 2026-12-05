import pytest
from helpers import SKILLS, make_skill

from skill_agent.catalog import SkillCatalog, SkillError, SkillNotFound, parse_skill


def test_scans_the_sample_skills():
    catalog = SkillCatalog.scan(SKILLS)
    assert catalog.names() == ["incident-summary", "invoice-check"]
    assert catalog.rejected == {}
    assert catalog.get("incident-summary").runs_as_subagent
    assert not catalog.get("invoice-check").runs_as_subagent


def test_catalogue_holds_metadata_only():
    listing, truncated = SkillCatalog.scan(SKILLS).render()
    assert "- invoice-check: Checks the arithmetic" in listing
    assert "- incident-summary (runs as subagent): " in listing
    assert "check_totals.py" not in listing  # the body is level 2, not in the catalogue
    assert truncated == []


def test_instructions_exclude_frontmatter():
    body = SkillCatalog.scan(SKILLS).get("invoice-check").instructions()
    assert body.startswith("# Invoice check")
    assert "description:" not in body


@pytest.mark.parametrize(
    ("folder", "frontmatter", "error"),
    [
        ("PDF-Tool", "name: PDF-Tool\ndescription: x", "invalid name"),
        ("pdf--tool", "name: pdf--tool\ndescription: x", "invalid name"),
        ("-pdf", "name: -pdf\ndescription: x", "invalid name"),
        ("pdf", "name: pdf-tool\ndescription: x", "does not match its folder"),
        ("pdf", "name: pdf\ndescription: ''", "description must be"),
        ("pdf", f"name: pdf\ndescription: {'x' * 1025}", "description must be"),
        ("pdf", "name: pdf\ndescription: x\nmetadata: [a]", "metadata must be"),
    ],
)
def test_rejects_skills_that_break_the_spec(tmp_path, folder, frontmatter, error):
    with pytest.raises(SkillError, match=error):
        parse_skill(make_skill(tmp_path, folder, frontmatter))


def test_bad_skill_is_skipped_not_fatal(tmp_path):
    make_skill(tmp_path, "good", "name: good\ndescription: Works.")
    make_skill(tmp_path, "bad", "name: Bad\ndescription: Breaks.")
    (tmp_path / "empty").mkdir()
    catalog = SkillCatalog.scan(tmp_path)
    assert catalog.names() == ["good"]
    assert set(catalog.rejected) == {"bad", "empty"}


def test_over_budget_shortens_descriptions_and_keeps_every_name(tmp_path):
    for i in range(40):
        make_skill(tmp_path, f"skill-{i:02}", f"name: skill-{i:02}\ndescription: {'y' * 300}")
    listing, truncated = SkillCatalog.scan(tmp_path).render(budget_chars=4000)
    assert len(listing) <= 4000
    assert len(truncated) == 40
    assert all(f"- skill-{i:02}: " in listing for i in range(40))


def test_unknown_skill():
    with pytest.raises(SkillNotFound):
        SkillCatalog.scan(SKILLS).get("tax-filing")
