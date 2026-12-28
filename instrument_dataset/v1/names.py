"""Add the standard vendor and instrument names to the published mentions tables.

    python -m instrument_dataset.v1.names --data data/hf --out data/named

Reads `data/<year>/shard=NNNN/mentions.parquet` and writes the same tables with four more columns (`vendor_id`, `vendor`,
`instrument_class_id`, `instrument_class`; see processing/taxonomy.py). Nothing else in them changes. It also writes the two
lookup tables, `taxonomy/vendors.parquet` and `taxonomy/instrument_classes.parquet`: every name with its spellings, most
common first, and its number of mentions. Run it after a change to the name dictionaries, then upload the result.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from processing.taxonomy import MAPPED_COLUMNS, SKIP_KINDS, Taxonomy

AFTER = {"instrument_type": ("instrument_class_id", "instrument_class"), "vendor_as_written": ("vendor_id", "vendor")}
Names = Dict[Tuple[Optional[str], Optional[str]], Tuple[Optional[str], ...]]  # (instrument type, vendor) -> the four names

_names: Names = {}  # set in each worker process
_taxonomy: Optional[Taxonomy] = None


def add_names(table: pa.Table, names: Names, taxonomy: Taxonomy) -> pa.Table:
    """The mentions table with the standard names after the names as printed. `names` caches pairs that were already mapped."""
    table = table.drop_columns([c for c in MAPPED_COLUMNS if c in table.column_names])
    rows = []
    for kind, itype, vendor in zip(*(table[c].to_pylist() for c in ("entity_kind", "instrument_type", "vendor_as_written"))):
        if kind in SKIP_KINDS:
            rows.append((None,) * len(MAPPED_COLUMNS))
            continue
        if (itype, vendor) not in names:
            names[itype, vendor] = tuple(taxonomy.values(kind, itype, vendor)[c] for c in MAPPED_COLUMNS)
        rows.append(names[itype, vendor])
    added = dict(zip(MAPPED_COLUMNS, zip(*rows))) if rows else dict.fromkeys(MAPPED_COLUMNS, ())
    for original, columns in AFTER.items():
        at = table.column_names.index(original) + 1
        for i, c in enumerate(columns):
            table = table.add_column(at + i, pa.field(c, pa.string()), pa.array(added[c], pa.string()))
    return table


def _start(names: Names) -> None:
    global _names, _taxonomy
    _names, _taxonomy = names, Taxonomy.from_repo()


def _map_pairs(pairs: List[Tuple[Optional[str], Optional[str]]]) -> List[Tuple[Optional[str], ...]]:
    tax = Taxonomy.from_repo()
    return [tuple(tax.values(None, itype, vendor)[c] for c in MAPPED_COLUMNS) for itype, vendor in pairs]


def _write(data: Path, out: Path, path: Path) -> int:
    table = add_names(pq.read_table(path, partitioning=None), _names, _taxonomy)
    target = out / path.relative_to(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression="zstd")
    return len(table)


def lookup_table(con: duckdb.DuckDBPyConnection, key: str, name: str, original: str, spellings: str) -> pa.Table:
    """One row per standard name. When two names share an id, the more common one is shown."""
    return con.sql(f"""
        with s as (select {key}, {name}, {original}, count(*) n from named where {key} is not null group by all),
             shown as (select {key}, {name} from (select {key}, {name}, sum(n) n from s group by all)
                       qualify row_number() over (partition by {key} order by n desc, {name}) = 1),
             merged as (select {key}, {original}, sum(n)::bigint n from s group by all)
        select {key}, any_value(shown.{name}) {name}, list({original} order by n desc, {original}) {spellings}, sum(n)::bigint n_mentions
        from merged join shown using ({key}) group by {key} order by n_mentions desc, {key}""").to_arrow_table()


def build(data: Path, out: Path, workers: int = 4) -> dict:
    files = sorted(data.glob("data/*/shard=*/mentions.parquet"))
    if not files:
        raise SystemExit(f"no mentions tables in {data}")
    con = duckdb.connect()
    con.execute("set enable_progress_bar=false")
    skip = ", ".join(f"'{k}'" for k in sorted(SKIP_KINDS))
    pairs = con.execute(f"select distinct instrument_type, vendor_as_written from read_parquet({[str(f) for f in files]}, union_by_name=true) "
                        f"where entity_kind not in ({skip})").fetchall()
    spawn = get_context("spawn")  # DuckDB runs threads, so forking is not safe
    with ProcessPoolExecutor(workers, spawn) as pool:
        names = dict(zip(pairs, chain.from_iterable(pool.map(_map_pairs, [pairs[i:i + 20000] for i in range(0, len(pairs), 20000)]))))
    with ProcessPoolExecutor(workers, spawn, initializer=_start, initargs=(names,)) as pool:
        rows = sum(pool.map(partial(_write, data, out), files))

    con.execute(f"create view named as select * from read_parquet({[str(out / f.relative_to(data)) for f in files]}, union_by_name=true)")
    vendors = lookup_table(con, "vendor_id", "vendor", "vendor_as_written", "aliases")
    classes = lookup_table(con, "instrument_class_id", "instrument_class", "instrument_type", "synonyms")
    (out / "taxonomy").mkdir(parents=True, exist_ok=True)
    pq.write_table(vendors, out / "taxonomy/vendors.parquet", compression="zstd")
    pq.write_table(classes, out / "taxonomy/instrument_classes.parquet", compression="zstd")
    return {"shards": len(files), "mentions": rows, "vendors": len(vendors), "instrument classes": len(classes)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="local copy of the dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    print(", ".join(f"{v:,} {k}" for k, v in build(a.data, a.out, a.workers).items()))


if __name__ == "__main__":
    main()
