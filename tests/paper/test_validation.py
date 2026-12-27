"""Scores for the two extractors: pooled rates, the vendor subset and paired bootstrap intervals."""

import pytest

from paper.analysis.validation import bootstrap, names_vendor, pooled, rates


def row(tp, fp, fn):
    return {"papers": 1, "tp": tp, "fp": fp, "fn": fn, "vendor_correct": 1, "vendor_in_reference": 2, "model_correct": 1, "model_in_reference": 4, "vendor_hallucinated": 0,
            "candidate_mentions": 10, "evidence_unverified": 1, "named_tp": 1, "named_fp": 0, "named_found": 1, "named_missed": 1, "unnamed_found": 1, "unnamed_missed": 3}


def test_vendor_subset_ignores_placeholders():
    assert names_vendor({"vendor_as_written": "JEOL"})
    assert not any(names_vendor({"vendor_as_written": v}) for v in (None, "", " Unknown ", "N/A"))


def test_rates_pool_items_not_papers():
    r = rates(pooled([row(8, 2, 0), row(0, 0, 8)]))
    assert r["precision"] == pytest.approx(0.8) and r["recall"] == pytest.approx(0.5)
    assert r["vendor_recall"] == pytest.approx(0.5) and r["used_per_paper"] == pytest.approx(5)


def test_bootstrap_is_paired_and_reproducible():
    rows = [row(i + 1, 1, 1) for i in range(20)]
    a = bootstrap({"x": rows, "y": rows}, n=50)
    assert a["difference"]["f1"] == [0.0, 0.0]
    assert a["x"]["f1"][0] < a["x"]["f1"][1]
    assert a == bootstrap({"x": rows, "y": rows}, n=50)
