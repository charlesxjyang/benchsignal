"""Cumulative API spend ledger: every paid command checks the total against a budget before it submits anything.

The ledger is an append-only JSON-lines file, so the limit holds across commands. Each paid run gets a run_id: its
projected cost counts until its actual cost is recorded, which then replaces the projection.

Budget: the PIPELINE_BUDGET_USD environment variable (cumulative, in US dollars). It defaults to 0, so nothing is
submitted until you set it. A spending limit on the API key itself is the hard backstop.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

LEDGER = Path(__file__).with_name("spend_ledger.jsonl")
DEFAULT_BUDGET_USD = 0.0


def budget_usd() -> float:
    return float(os.environ.get("PIPELINE_BUDGET_USD", DEFAULT_BUDGET_USD))


def record(ledger: Path, run_id: str, what: str, projected_usd: Optional[float] = None, actual_usd: Optional[float] = None) -> None:
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": run_id, "what": what,
             "projected_usd": projected_usd, "actual_usd": actual_usd}
    with ledger.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def ledger_spent(ledger: Path) -> float:
    if not ledger.exists():
        return 0.0
    runs: Dict[str, float] = {}
    actual: Dict[str, float] = {}
    for line in ledger.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("actual_usd") is not None:
            actual[entry["run_id"]] = actual.get(entry["run_id"], 0.0) + entry["actual_usd"]
        elif entry.get("projected_usd") is not None:
            runs[entry["run_id"]] = entry["projected_usd"]
    return round(sum(actual.values()) + sum(v for k, v in runs.items() if k not in actual), 4)


def check_budget(ledger: Path, projected_usd: float, budget_usd: float) -> None:
    spent = ledger_spent(ledger)
    if spent + projected_usd > budget_usd:
        raise SystemExit(f"Refusing: ${spent:.2f} already spent + ${projected_usd:.2f} projected exceeds the "
                         f"${budget_usd:.2f} budget. Set PIPELINE_BUDGET_USD to allow more.")
