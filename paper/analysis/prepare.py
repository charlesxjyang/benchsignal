"""Download the pinned dataset revision and build the two analysis tables the paper uses.

    python -m paper.analysis.prepare --data data/hf --cache data/paper_cache [--download]

papers.parquet  one row per in-scope paper whose extraction succeeded
used.parquet    one row per instrument or accessory the authors used, with instrument class and vendor
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from paper.analysis.definitions import address_country, is_krios, tem_kind
from processing.taxonomy import Taxonomy

REPO_ID = "charlesxjyang/benchsignal"
REVISION = "26bdc195856554e9074f1485eab289a18ef93223"
FIRST_TOPUP = 96  # 2026 shards from this one on hold works that OpenAlex indexed after the first listing
RUNS = {2025: "'december'", 2026: f"case when cast(shard as int) < {FIRST_TOPUP} then 'first' else 'second' end"}
EXCLUDED = ("Mathematics", "Computer Science", "Nursing", "Health Professions")
USED = "entity_kind in ('instrument','instrument_accessory') and usage_role = 'used_in_this_work'"


def download(data: Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=data)


def connect(data: Path) -> duckdb.DuckDBPyConnection:
    """Views m0, p0 and w0 over every released year. Shard numbers restart in each year, so `draw` says which listing a row
    comes from: 'first' and 'second' for 2026, 'december' for December 2025."""
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    for view, top, name in [("m0", "data", "mentions"), ("p0", "data", "papers"), ("w0", "raw", "works")]:
        con.execute(f"create view {view} as " + " union all by name ".join(
            f"select *, {draw} as draw from read_parquet('{data}/{top}/{year}/*/{name}.parquet', union_by_name=true)" for year, draw in RUNS.items()))
    return con


def prepare(data: Path, cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    con, tax = connect(data), Taxonomy.from_repo()
    repeated = con.execute("select count(*) - count(distinct work_id) from w0").fetchall()[0][0]
    assert not repeated, f"{repeated} works are listed twice"
    con.execute(f"""copy (select work_id, first_author_country fc, countries, field, source, document_type, language, license,
        n_used_instruments nu, model extractor, publication_date, draw, cast(shard as int) shard from p0 where status='ok') to '{cache}/papers.parquet' (format parquet)""")

    pairs = con.execute(f"select instrument_type t, vendor_as_written v, count(*) n from m0 where {USED} group by 1, 2").df()
    pairs["t"], pairs["v"] = pairs.t.astype(object).where(pairs.t.notna(), None), pairs.v.astype(object).where(pairs.v.notna(), None)
    classes = {t: tax.classes(t) for t in pairs.t.unique()}
    pairs["c"] = [classes[t] for t in pairs.t]
    pairs["vendor"] = [tax.vendors(v, t) for t, v in zip(pairs.t, pairs.v)]

    em = con.execute(f"""select distinct instrument_type t, technique tq, model_as_written md from m0
        where {USED} and entity_kind='instrument' and regexp_matches(lower(instrument_type), 'microscop|tem|tomograph|electron')""").df()
    em = em.astype(object).where(em.notna(), None)
    em["em"] = [tem_kind(t, tq, md) for t, tq, md in zip(em.t, em.tq, em.md)]
    em["krios"] = [k == "cryo-EM" and is_krios(md) for k, md in zip(em.em, em.md)]
    em = em[em.em.notna()]

    loc = con.execute(f"select distinct vendor_location_as_written l from m0 where {USED} and vendor_location_as_written is not null").df()
    loc["lc"] = [address_country(x) for x in loc.l]
    loc = loc[loc.lc.notna()]

    for name, df in [("pairs", pairs), ("em", em), ("loc", loc)]:
        con.register(name, df)
    con.execute(f"""copy (
        select m.work_id, m.entity_kind kind, pairs.c, pairs.vendor, m.vendor_as_written vw, m.model_as_written md, m.instrument_type t,
               m.technique tq, m.facility_as_written fac, m.evidence_verified ev, em.em, coalesce(em.krios, false) krios, loc.lc, m.model extractor
        from (select * from m0 where {USED}) m
        left join pairs on m.instrument_type is not distinct from pairs.t and m.vendor_as_written is not distinct from pairs.v
        left join em on m.entity_kind='instrument' and m.instrument_type is not distinct from em.t
             and m.technique is not distinct from em.tq and m.model_as_written is not distinct from em.md
        left join loc on m.vendor_location_as_written = loc.l
        join (select work_id from p0 where status='ok') using (work_id)
    ) to '{cache}/used.parquet' (format parquet)""")
    n_in = con.execute(f"select count(*) from m0 where {USED}").fetchall()[0][0]
    n_out = con.execute(f"select count(*) from '{cache}/used.parquet'").fetchall()[0][0]
    assert n_in == n_out, f"join changed the row count: {n_in} -> {n_out}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download(a.data)
    prepare(a.data, a.cache)
