"""Count the articles OpenAlex lists in the paper's scope for each publication year, and save them for the cost estimate.

    python -m paper.analysis.corpus_size
"""

from __future__ import annotations

import datetime
import json
import urllib.parse
import urllib.request
from pathlib import Path

from instrument_dataset.v1.run2026 import SCOPE

OUT = Path(__file__).resolve().parents[1] / "data" / "corpus_size.json"


def main() -> None:
    query = urllib.parse.urlencode({"filter": f"{SCOPE},publication_year:2018-2026", "group_by": "publication_year"})
    with urllib.request.urlopen(f"https://api.openalex.org/works?{query}", timeout=60) as r:
        groups = json.load(r)["group_by"]
    counts = {g["key"]: g["count"] for g in sorted(groups, key=lambda g: g["key"])}
    OUT.write_text(json.dumps({"read_on": datetime.date.today().isoformat(), "filter": SCOPE, "articles_by_year": counts}, indent=1) + "\n")


if __name__ == "__main__":
    main()
