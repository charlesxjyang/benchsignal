"""Consistency check before switching the 2026 run to another model: re-extract papers Haiku already did and compare.

    python -m instrument_dataset.eval.consistency sample  --shard 67 --n 100 --out data/consistency
    python -m instrument_dataset.eval.run_batch submit  --configs luna_med_full --manifest data/consistency/manifest.csv \
        --testset data/consistency/work/papers --runs data/consistency/runs --max-usd 2
    python -m instrument_dataset.eval.run_batch collect --configs luna_med_full --runs data/consistency/runs
    python -m instrument_dataset.eval.consistency compare --out data/consistency --candidate luna_med_full

`sample` draws papers whose Haiku extraction succeeded in a finished shard, downloads their text again (the shard's
texts are deleted after upload) and copies Haiku's results rows. Papers whose text no longer matches Haiku's evidence
closely are still compared; the evidence check in `compare` reports how often each model's quotes are found.
`compare` scores the candidate against Haiku with the test-set scorer (matching on type, vendor, model and evidence).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from instrument_dataset.eval.score import Totals, _scored, _value, score_paper

REFERENCE = "haiku_med_full"


def pick_keys(results: Sequence[dict], n: int, seed: int = 0) -> List[str]:
    ok = sorted(r["key"] for r in results if r.get("output") is not None)
    return sorted(random.Random(seed).sample(ok, min(n, len(ok))))


def sample(shard: int, n: int, out: Path, workers: int = 8) -> None:
    from instrument_dataset.fulltext.web import PoliteFetcher
    from instrument_dataset.fulltext.s3 import s3_client
    from instrument_dataset.v1.pilot import acquire_works
    from instrument_dataset.v1.run2026 import DATA, in_scope

    work = DATA / "work" / f"{shard:04d}"
    haiku = [json.loads(line) for line in (work / "runs" / f"{REFERENCE}.results.jsonl").open()]
    keys = set(pick_keys(haiku, n))
    with gzip.open(DATA / "shards" / f"{shard:04d}.works.jsonl.gz", "rt") as handle:
        works = [w for w in map(json.loads, handle) if in_scope(w) and w["id"].split("/")[-1] in keys]
    rows = acquire_works(works, out / "work", workers, s3_client(anonymous=True), PoliteFetcher())
    acquired = {r["key"] for r in rows}
    (out / "runs").mkdir(parents=True, exist_ok=True)
    with (out / "runs" / f"{REFERENCE}.results.jsonl").open("w") as handle:
        for row in haiku:
            if row["key"] in acquired:
                handle.write(json.dumps(row) + "\n")
    with (out / "work" / "manifest.csv").open() as src, (out / "manifest.csv").open("w", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(r for r in reader if r["key"] in acquired)
    print(f"sampled {len(keys)} Haiku-extracted papers from shard {shard}; re-acquired {len(acquired)} into {out}")


def _used(mentions: Sequence[dict]) -> List[dict]:
    return _scored(mentions)


def compare(out: Path, candidate: str) -> dict:
    from instrument_dataset.eval.run_batch import paper_text

    def load(name: str) -> Dict[str, dict]:
        return {r["key"]: r for r in map(json.loads, (out / "runs" / f"{name}.results.jsonl").open())}

    reference, cand = load(REFERENCE), load(candidate)
    papers = list(csv.DictReader((out / "manifest.csv").open()))
    totals, reverse, doc_agree, counts = Totals(), Totals(), 0, {"ref_used": 0, "cand_used": 0, "cand_failed": 0}
    for paper in papers:
        ref_out = (reference.get(paper["key"]) or {}).get("output")
        cand_out = (cand.get(paper["key"]) or {}).get("output")
        if ref_out is None:
            continue
        if cand_out is None:
            counts["cand_failed"] += 1
            continue
        text = paper_text(out / "work" / "papers", paper["key"], "full")
        totals.add(score_paper(cand_out["mentions"], ref_out["mentions"], text))
        reverse.add(score_paper(ref_out["mentions"], cand_out["mentions"], text))
        doc_agree += cand_out.get("document_type") == ref_out.get("document_type")
        counts["ref_used"] += len(_used(ref_out["mentions"]))
        counts["cand_used"] += len(_used(cand_out["mentions"]))
    report = {"papers": len(papers), "compared": totals.papers, **counts,
              "document_type_agreement": round(doc_agree / max(1, totals.papers), 3),
              f"{candidate}_vs_{REFERENCE}": totals.summary(), f"{REFERENCE}_vs_{candidate}": reverse.summary()}
    (out / f"compare_{candidate}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sample", "compare"])
    parser.add_argument("--shard", type=int, default=67)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("data/consistency"))
    parser.add_argument("--candidate", default="luna_med_full")
    args = parser.parse_args(argv)
    if args.command == "sample":
        sample(args.shard, args.n, args.out)
    else:
        compare(args.out, args.candidate)


if __name__ == "__main__":
    main()
