"""Add a finished run's tables to the public dataset.

    python -m instrument_dataset.v1.release stage --run data/run --released data/hf --out data/release --year 2025
    python -m instrument_dataset.v1.release upload --out data/release --hf-repo auto --tag v0.1

`stage` copies the run's shard tables (`data/<year>/`, `raw/<year>/`) without the works that are already released under another
year: OpenAlex sometimes changes a work's publication date between two listings, and `work_id` must stay unique across the
dataset. It then looks for anything shaped like an API key in every text column and stops if it finds one.
`upload` sends the staged tables and the dataset card in one commit and tags it. An existing tag is never moved.
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from instrument_dataset.v1.publish import dataset_id

CARD = Path(__file__).with_name("dataset_card.md")
KEY = re.compile(r"AIza[0-9A-Za-z_-]{35}|sk-(?:ant|proj|svcacct)-[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z]{40,}|hf_[0-9A-Za-z]{30,}|gh[pousr]_[0-9A-Za-z]{36}"
                 r"|(?:AKIA|ASIA)[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")


def drop_works(table: pa.Table, works: Set[str]) -> pa.Table:
    return table.filter(pc.invert(pc.is_in(table["work_id"], value_set=pa.array(sorted(works), pa.string()))))


def key_like(table: pa.Table) -> List[str]:
    """Names of the text columns that hold something shaped like an API key (values are never shown)."""
    found = []
    for name, column in zip(table.column_names, table.columns):
        while pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            column = pc.list_flatten(column)
        if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            if pc.any(pc.match_substring_regex(column, KEY.pattern)).as_py():
                found.append(name)
    return found


def released_works(released: Path, year: int) -> Set[str]:
    """Works already released under any other year."""
    files = [f for f in released.glob("raw/*/*/works.parquet") if f.parts[-3] != str(year)]
    return {w for f in files for w in pq.read_table(f, columns=["work_id"])["work_id"].to_pylist()}


def stage(run: Path, released: Path, out: Path, year: int) -> dict:
    seen, counts = released_works(released, year), {}
    files = sorted(run.glob(f"data/{year}/*/*.parquet")) + sorted(run.glob(f"raw/{year}/*/*.parquet"))
    if not files:
        raise SystemExit(f"no {year} tables in {run}")

    def copy(f: Path) -> tuple:
        table = pq.read_table(f, partitioning=None)
        kept = drop_works(table, seen)
        if key_like(kept):
            raise SystemExit(f"{f}: possible API key in {key_like(kept)}")
        target = out / f.relative_to(run)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(kept, target, compression="zstd")
        return (f.parts[-4], f.stem), len(kept), len(table) - len(kept)

    with ThreadPoolExecutor(8) as pool:
        for key, kept, dropped in pool.map(copy, files):
            a, b = counts.get(key, (0, 0))
            counts[key] = (a + kept, b + dropped)
    return counts


def upload(out: Path, hf_repo: str, tag: str, card: Path = CARD) -> str:
    from huggingface_hub import HfApi

    api = HfApi()  # uses HF_TOKEN or the saved login
    repo = dataset_id(api, hf_repo)
    if tag in {t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags}:
        raise SystemExit(f"{tag} already exists on {repo}; releases are never moved")
    ops = operations(out, card)
    commit = api.create_commit(repo, ops, repo_type="dataset", commit_message=f"{tag}: {len(ops) - 1} new tables and the dataset card")
    api.create_tag(repo, tag=tag, revision=commit.oid, repo_type="dataset")
    return commit.oid


def operations(out: Path, card: Path) -> Iterable:
    from huggingface_hub import CommitOperationAdd

    files = sorted(f for top in ("data", "raw", "taxonomy") for f in (out / top).rglob("*.parquet"))
    return [CommitOperationAdd("README.md", str(card))] + [CommitOperationAdd(str(f.relative_to(out)), str(f)) for f in files]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--run", type=Path, required=True, help="folder with the run's data/<year>/ and raw/<year>/")
    s.add_argument("--released", type=Path, required=True, help="local copy of the public dataset")
    s.add_argument("--year", type=int, required=True)
    u = sub.add_parser("upload")
    u.add_argument("--hf-repo", required=True, help="'auto' for the published dataset")
    u.add_argument("--tag", required=True)
    for p in (s, u):
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "stage":
        for (top, name), (kept, dropped) in sorted(stage(a.run, a.released, a.out, a.year).items()):
            print(f"{top}/{a.year} {name}: {kept:,} rows, {dropped:,} left out (work already released)")
    else:
        print("released as", upload(a.out, a.hf_repo, a.tag))


if __name__ == "__main__":
    main()
