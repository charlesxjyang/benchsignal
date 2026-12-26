"""Tests for the cumulative API spend ledger that caps total spend across commands."""

import pytest

from instrument_dataset.eval.spend import check_budget, ledger_spent, record


def test_actual_cost_replaces_projection_for_the_same_run(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    record(ledger, run_id="r1", what="submit haiku", projected_usd=10.0)
    record(ledger, run_id="r2", what="submit sonnet", projected_usd=5.0)
    assert ledger_spent(ledger) == 15.0
    record(ledger, run_id="r1", what="collect haiku", actual_usd=7.5)
    assert ledger_spent(ledger) == 12.5


def test_missing_ledger_means_nothing_spent(tmp_path):
    assert ledger_spent(tmp_path / "none.jsonl") == 0.0


def test_check_budget_refuses_when_total_would_exceed_cap(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    record(ledger, run_id="r1", what="earlier", actual_usd=41.0)
    check_budget(ledger, projected_usd=18.0, budget_usd=60.0)  # 59 <= 60: allowed
    with pytest.raises(SystemExit, match="budget"):
        check_budget(ledger, projected_usd=20.0, budget_usd=60.0)
