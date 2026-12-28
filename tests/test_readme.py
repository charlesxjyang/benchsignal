"""The README must name files that exist, and its example must be valid."""

import re
from pathlib import Path

from instrument_dataset.v1.publish import DATASET_NAME

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text()
CARD = (REPO / "instrument_dataset" / "v1" / "dataset_card.md").read_text()  # the README on Hugging Face


def test_named_paths_exist():
    links = re.findall(r"\]\((?!http|\.\./)([^)#]+)\)", README)
    table = re.search(r"## Repository\n(.*?)\n## ", README, re.S).group(1)
    paths = links + re.findall(r"`([^`]+)`", " ".join(row.split("|")[1] for row in table.splitlines() if "`" in row))
    assert len(paths) > 7
    assert [p for p in paths if not (REPO / p).exists()] == []


def test_dataset_name_and_example():
    assert f'/{DATASET_NAME}"' in README
    for code in re.findall(r"```python\n(.*?)```", README + CARD, re.S):
        compile(code, "README.md", "exec")


def test_dataset_card_has_the_same_counts():
    rows = re.findall(r"^\| (?:Articles|Mentions|Instruments) .*\|$", README, re.M)
    assert len(rows) == 4
    assert [r for r in rows if r not in CARD] == []


def test_named_settings_are_read_by_the_code():
    code = "".join(p.read_text() for p in (REPO / "instrument_dataset").rglob("*.py"))
    settings = set(re.findall(r"`((?:PIPELINE|OPENAI|OPENALEX)_[A-Z_]+)", README))
    assert len(settings) > 5
    assert [v for v in settings if f'environ.get("{v}"' not in code] == []


def test_named_commands_exist():
    source = (REPO / "instrument_dataset" / "v1" / "run2026.py").read_text()
    choices = re.search(r'"command", choices=\[(.*?)\]', source).group(1)
    commands = set(re.findall(r"run2026 (\w+)", README))
    assert {"enumerate", "topup", "run", "status"} <= commands
    assert [c for c in commands if f'"{c}"' not in choices] == []
