"""The README must name files that exist, and its example must be valid."""

import re
from pathlib import Path

from instrument_dataset.v1.publish import DATASET_NAME

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text()


def test_named_paths_exist():
    links = re.findall(r"\]\((?!http|\.\./)([^)#]+)\)", README)
    table = re.search(r"## Repository\n(.*?)\n## ", README, re.S).group(1)
    paths = links + re.findall(r"`([^`]+)`", " ".join(row.split("|")[1] for row in table.splitlines() if "`" in row))
    assert len(paths) > 7
    assert [p for p in paths if not (REPO / p).exists()] == []


def test_dataset_name_and_example():
    assert f'/{DATASET_NAME}"' in README
    for code in re.findall(r"```python\n(.*?)```", README, re.S):
        compile(code, "README.md", "exec")
