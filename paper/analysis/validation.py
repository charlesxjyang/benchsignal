"""Score both extractors against the reference annotations, with uncertainty.

    python -m paper.analysis.validation --runs <run files> --testset <paper texts>

Matching is the pipeline's scorer (instrument_dataset/eval/score.py), unchanged. This adds what the paper needs:
all configurations on the same papers, a separate score for items that name a vendor, and bootstrap intervals over papers.
Writes paper/data/validation.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

CONFIGS = ["sonnet_med_full", "haiku_med_full", "luna_med_std", "haiku_low_full", "haiku_low_methods"]
EXTRACTORS = ("haiku_med_full", "luna_med_std")
OUT = Path(__file__).resolve().parents[1] / "data" / "validation.json"
UNKNOWN = {"", "unknown", "n/a", "na", "none", "not specified", "not stated", "null"}


def names_vendor(mention: dict) -> bool:
    return (mention.get("vendor_as_written") or "").strip().casefold() not in UNKNOWN


def rates(c: Dict[str, float]) -> Dict[str, float]:
    """Pooled rates from summed counts. Vendor and model recall are over every reference item that has one, found or not."""
    p, r = c["tp"] / (c["tp"] + c["fp"]), c["tp"] / (c["tp"] + c["fn"])
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r),
            "vendor_recall": c["vendor_correct"] / c["vendor_in_reference"], "model_recall": c["model_correct"] / c["model_in_reference"],
            "invented_vendor": c["vendor_hallucinated"] / c["tp"], "unverified": c["evidence_unverified"] / c["candidate_mentions"],
            "named_precision": c["named_tp"] / (c["named_tp"] + c["named_fp"]), "named_recall": c["named_found"] / (c["named_found"] + c["named_missed"]),
            "unnamed_recall": c["unnamed_found"] / (c["unnamed_found"] + c["unnamed_missed"]), "used_per_paper": (c["tp"] + c["fp"]) / c["papers"]}


def pooled(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    total: Dict[str, float] = defaultdict(float)
    for row in rows:
        for k, v in row.items():
            total[k] += v
    return total


def bootstrap(per_paper: Dict[str, Sequence[Dict[str, float]]], n: int = 2000, seed: int = 0) -> dict:
    """95% percentile intervals from resampling papers, the same papers for every configuration, so differences are paired."""
    names = list(per_paper)
    keys = sorted(per_paper[names[0]][0])
    counts = {c: np.array([[row[k] for k in keys] for row in per_paper[c]], float) for c in names}
    size = len(per_paper[names[0]])
    picks = np.random.default_rng(seed).integers(0, size, (n, size))
    draws = {c: [rates(dict(zip(keys, counts[c][p].sum(0)))) for p in picks] for c in names}
    interval = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = {c: {m: interval([d[m] for d in draws[c]]) for m in draws[c][0]} for c in names}
    a, b = names[0], names[1]
    out["difference"] = {m: interval([y[m] - x[m] for x, y in zip(draws[a], draws[b])]) for m in draws[a][0]}
    return out


def count_paper(score, candidate: Sequence[dict], reference: Sequence[dict], text: str) -> Dict[str, float]:
    row = dict(vars(score.score_paper(candidate, reference, text)))
    cand, ref = score._scored(candidate), score._scored(reference)
    named = score.score_paper([m for m in cand if names_vendor(m)], ref, text)
    found = score.score_paper(cand, [m for m in ref if names_vendor(m)], text)
    other = score.score_paper(cand, [m for m in ref if not names_vendor(m)], text)
    row.update(named_tp=named.tp, named_fp=named.fp, named_found=found.tp, named_missed=found.fn, unnamed_found=other.tp, unnamed_missed=other.fn)
    return row


def _count(code: str, job: tuple) -> Dict[str, float]:
    if code not in sys.path:
        sys.path.insert(0, code)
    from instrument_dataset.eval import score
    return count_paper(score, *job)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--testset", required=True, type=Path)
    ap.add_argument("--code", default=Path("."), type=Path, help="checkout to take the scorer from")
    a = ap.parse_args()
    sys.path.insert(0, str(a.code))
    from instrument_dataset.eval import run_batch, score

    papers = list(csv.DictReader((a.code / "instrument_dataset/eval/testset_v1/manifest.csv").open()))
    reference = score.load_run(a.runs, "opus_ref")
    papers = [p for p in papers if (reference.get(p["key"]) or {}).get("output")]
    texts = {p["key"]: run_batch.paper_text(a.testset, p["key"], "full") for p in papers}
    report = {"papers": len(papers), "configs": {}}
    loaded = {name: score.load_run(a.runs, name) for name in CONFIGS}
    jobs = [(((loaded[name].get(p["key"]) or {}).get("output") or {}).get("mentions", []), reference[p["key"]]["output"]["mentions"], texts[p["key"]])
            for name in CONFIGS for p in papers]
    with ProcessPoolExecutor() as pool:
        counted = list(pool.map(partial(_count, str(a.code)), jobs, chunksize=20))
    per_paper = {name: counted[i * len(papers):(i + 1) * len(papers)] for i, name in enumerate(CONFIGS)}
    for name, run in loaded.items():
        rows = per_paper[name]
        groups = defaultdict(list)
        for p, row in zip(papers, rows):
            groups[p["field_group"]].append(row)
        cost = score.profile(list(run.values()), run_batch.CONFIGS[name]["model"])["batch_cost_per_paper"]
        report["configs"][name] = {**rates(pooled(rows)), "batch_cost_per_paper": cost, "f1_by_field_group": {g: rates(pooled(v))["f1"] for g, v in sorted(groups.items())}}
    used = [score._scored(reference[p["key"]]["output"]["mentions"]) for p in papers]
    report["reference"] = {"used_per_paper": sum(map(len, used)) / len(papers), "items": sum(map(len, used)), "named": sum(names_vendor(m) for u in used for m in u)}
    report["intervals"] = bootstrap({c: per_paper[c] for c in EXTRACTORS})
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    for name, r in report["configs"].items():
        print(name, {k: round(v, 3) for k, v in r.items() if not isinstance(v, dict)})
    print("reference", report["reference"], "\nLuna minus Haiku", {k: [round(x, 3) for x in v] for k, v in report["intervals"]["difference"].items()})


if __name__ == "__main__":
    main()
