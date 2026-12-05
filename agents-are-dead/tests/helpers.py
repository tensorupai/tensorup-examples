from pathlib import Path

from skill_agent.model import Message, ToolCall

SKILLS = Path(__file__).parents[1] / "skills"

INVOICE_OK = (
    '{"lines": [{"qty": 3, "unit_price": "19.99", "total": "59.97"}],'
    ' "subtotal": "59.97", "tax_rate": "0.2", "tax": "11.99", "total": "71.96"}'
)
INVOICE_BAD = INVOICE_OK.replace('"total": "71.96"', '"total": "71.97"')


def make_skill(
    root: Path,
    folder: str,
    frontmatter: str,
    body: str = "Do it.\n",
    files: dict[str, str] | None = None,
) -> Path:
    path = root / folder
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n{body}")
    for rel, text in (files or {}).items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)
    return path


def call(tool: str, call_id: str = "c1", /, **arguments: object) -> Message:
    return Message("assistant", tool_calls=(ToolCall(call_id, tool, dict(arguments)),))


def answer(text: str) -> Message:
    return Message("assistant", text)
