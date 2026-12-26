"""Re-extract papers Haiku refused with Luna, and replace their rows in the 2026 tables.

Haiku 5.5 refused ~0.25% of papers in shards 0000-0067. Their texts were deleted after upload, so `prepare`
downloads them again; the paid step goes through run_batch (estimate, spend ledger, budget check) on the
standard-API Luna config; `apply` swaps each refused paper's row and mentions for Luna's (model = gpt-6-luna,
extraction_version v1:luna_med_std:...), then rebuilds the published tables and re-uploads the shard.
A paper whose text can no longer be fetched keeps its Haiku refusal row.

    python -m instrument_dataset.v1.refusals prepare --out data/refusals2026
    python -m instrument_dataset.eval.run_batch estimate --configs luna_med_std --manifest data/refusals2026/work/manifest.csv \
        --testset data/refusals2026/work/papers
    python -m instrument_dataset.eval.run_batch submit  --configs luna_med_std ... --runs data/refusals2026/runs --max-usd 15
    python -m instrument_dataset.eval.run_batch collect --configs luna_med_std --runs data/refusals2026/runs
    python -m instrument_dataset.v1.refusals apply --out data/refusals2026 --hf-repo auto
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

CONFIG = "luna_med_std"


def refused_work_ids(papers: Sequence[dict]) -> List[str]:
    return [p["work_id"] for p in papers if p["status"] == "refusal" and str(p.get("model", "")).startswith("claude")]


def replace_rows(papers: List[dict], mentions: List[dict], new_papers: Sequence[dict], new_mentions: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """Swap the rows of re-extracted papers (matched on work_id); every mention row gets the model of its paper."""
    new = {p["work_id"]: p for p in new_papers}
    out_papers = [new.get(p["work_id"], p) for p in papers]
    model = {p["work_id"]: p.get("model") for p in out_papers}
    out_mentions = [m for m in mentions if m["work_id"] not in new] + [m for m in new_mentions if m["work_id"] in new]
    columns = list(dict.fromkeys([*(mentions[0].keys() if mentions else []), *(new_mentions[0].keys() if new_mentions else []), "model"]))
    out_mentions = [{c: (m.get(c) if c != "model" else model.get(m["work_id"])) for c in columns} for m in out_mentions]
    return out_papers, out_mentions


def haiku_shards() -> List[int]:
    from instrument_dataset.v1.run2026 import load_state, shard_config, shard_numbers

    return [n for n in shard_numbers() if load_state(n).get("stage") == "done" and shard_config(load_state(n)).startswith("haiku")]


def prepare(out: Path, workers: int = 8) -> None:
    import pyarrow.parquet as pq

    from instrument_dataset.fulltext.web import PoliteFetcher
    from instrument_dataset.fulltext.s3 import s3_client
    from instrument_dataset.v1.pilot import acquire_works
    from instrument_dataset.v1.run2026 import DATA, in_scope

    wanted: Dict[str, int] = {}
    for n in haiku_shards():
        for wid in refused_work_ids(pq.read_table(DATA / "tables" / f"{n:04d}" / "papers.parquet").to_pylist()):
            wanted[wid] = n
    works = []
    for n in sorted(set(wanted.values())):
        with gzip.open(DATA / "shards" / f"{n:04d}.works.jsonl.gz", "rt") as handle:
            works += [w for w in map(json.loads, handle) if w["id"] in wanted and in_scope(w)]
    out.mkdir(parents=True, exist_ok=True)
    (out / "shard_of.json").write_text(json.dumps(wanted))
    rows = acquire_works(works, out / "work", workers, s3_client(anonymous=True), PoliteFetcher())
    print(f"{len(wanted)} Haiku refusals in {len(set(wanted.values()))} shards; re-acquired {len(rows)} of {len(works)}")


def apply(out: Path, hf_repo: Optional[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from instrument_dataset.v1.publish import write_published
    from instrument_dataset.v1.run2026 import DATA, load_state, save_state
    from instrument_dataset.v1.spec import PROMPT_VERSION
    from instrument_dataset.v1.tables import build_tables

    shard_of = json.loads((out / "shard_of.json").read_text())
    manifest = list(csv.DictReader((out / "work" / "manifest.csv").open()))
    results = {r["key"]: r for r in map(json.loads, (out / "runs" / f"{CONFIG}.results.jsonl").open())}
    new_papers, new_mentions = build_tables([r for r in manifest if r["key"] in results], results, out / "work" / "papers", PROMPT_VERSION, CONFIG)
    by_shard: Dict[int, Tuple[List[dict], List[dict]]] = {}
    for p in new_papers:
        by_shard.setdefault(shard_of[p["work_id"]], ([], []))[0].append(p)
    for m in new_mentions:
        by_shard[shard_of[m["work_id"]]][1].append(m)

    upload = None
    if hf_repo:
        from instrument_dataset.v1.run2026 import hf_uploader

        upload = hf_uploader(hf_repo)
    for n, (shard_papers, shard_mentions) in sorted(by_shard.items()):
        tables = DATA / "tables" / f"{n:04d}"
        papers = pq.read_table(tables / "papers.parquet").to_pylist()
        mentions = pq.read_table(tables / "mentions.parquet").to_pylist()
        papers, mentions = replace_rows(papers, mentions, shard_papers, shard_mentions)
        pq.write_table(pa.Table.from_pylist(papers), tables / "papers.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(mentions), tables / "mentions.parquet", compression="zstd")
        uploaded = upload(tables, n) if upload else bool(write_published(tables, DATA / "published" / f"{n:04d}"))
        state = load_state(n)
        state["refusal_rerun"] = {"config": CONFIG, "papers": len(shard_papers), "ok": sum(p["status"] == "ok" for p in shard_papers),
                                  "mentions": len(shard_mentions), "cost_usd": round(sum(p["batch_cost_usd"] for p in shard_papers), 4),
                                  "uploaded": bool(uploaded)}
        save_state(n, state)
        logger.info("shard %d: %d refused papers re-extracted with %s (%d ok), uploaded=%s", n, len(shard_papers), CONFIG,
                    state["refusal_rerun"]["ok"], uploaded)
    print(f"replaced {len(new_papers)} papers ({sum(p['status'] == 'ok' for p in new_papers)} ok, {len(new_mentions)} mentions) "
          f"in {len(by_shard)} shards")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "apply"])
    parser.add_argument("--out", type=Path, default=Path("data/refusals2026"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hf-repo", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "prepare":
        prepare(args.out, args.workers)
    else:
        apply(args.out, args.hf_repo)


if __name__ == "__main__":
    main()
