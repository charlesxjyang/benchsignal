"""Published shard tables: one `papers` row per work with full text, and `mentions` merged within each paper.

The raw shard tables (works, papers, mentions as extracted) stay under `raw/<year>/shard=NNNN/` on the Hugging Face
dataset; the published ones go to `data/<year>/shard=NNNN/`:

* papers   = OpenAlex work metadata joined with the extraction result, only for works whose full text was fetched
             (works with no fetchable full text are dropped; failed extractions stay, with their `status`), and only
             for in-scope fields: shards 0000-0009 were extracted before Nursing and Health Professions were excluded,
             so those papers (and their mentions) are dropped here by `field`.
* mentions = the model's mentions with duplicates of the same item within one paper merged, and a `model` column on
             every row (Haiku shards were built before mentions carried one).

Merging is deterministic (no LLM judgements or keyword heuristics). Within one paper and one
entity_kind, two mentions are the same item when
  1. their vendor and model match after normalising (case, spaces and punctuation ignored; any script), or, with no
     model, their (non-empty) vendor and instrument_type match; or
  2. one has no vendor and its model matches the model of a vendor-named mention; or
  3. one has no vendor and its model is an abbreviation (2-8 characters, no spaces, mostly capitals) that the paper
     defines in brackets for exactly one other mention of the same instrument_type: that mention's model is
     "Multi-Trait Analysis of GWAS (MTAG)", or its evidence quote has its model directly followed by the bracket, as in
     "Freestyle Libre Pro 2 (FSLP)".
Mentions with neither vendor nor model (e.g. two "laser" rows) are never merged: nothing says they are one item.
The merged row keeps the most complete mention (vendor, model, location filled) and fills its empty fields from the
others; `usage_role` is the strongest role among them; `merged_mention_indexes` lists the raw mentions it covers.
`vendor_id`, `vendor`, `instrument_class_id` and `instrument_class` (processing/taxonomy.py) are set after merging.

    python -m instrument_dataset.v1.publish --tables data/run2026/tables --hf-repo auto
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from processing.taxonomy import Taxonomy

logger = logging.getLogger(__name__)

DATASET_NAME = "benchsignal"  # on Hugging Face

SCORED_KINDS = {"instrument", "instrument_accessory"}
ROLE_RANK = {"used_in_this_work": 0, "subject_of_study": 1, "simulated_or_designed": 2, "referenced_from_other_work": 3}
FILL_FIELDS = ("vendor_as_written", "model_as_written", "facility_as_written", "vendor_location_as_written",
               "instrument_type", "technique", "location_in_paper")
DROP_WORK_FIELDS = ("acquired", "acquired_from", "acquisition_error")
DROP_PAPER_FIELDS = ("key", "year")
EXCLUDED_FIELD_NAMES = {"Mathematics", "Computer Science", "Nursing", "Health Professions"}  # = run2026.EXCLUDED_FIELDS


def dataset_id(api, hf_repo: str) -> str:
    """The dataset to write to: 'auto' means the published dataset in the token owner's account."""
    return f"{api.whoami()['name']}/{DATASET_NAME}" if hf_repo == "auto" else hf_repo


def norm(value: Optional[str]) -> str:
    return re.sub(r"[\W_]", "", (value or "").casefold())  # keeps letters of any script


def _is_abbreviation(model: Optional[str]) -> bool:
    text = (model or "").strip()
    letters = [c for c in text if c.isalpha()]
    return (2 <= len(text) <= 8 and " " not in text and len(letters) >= 2
            and sum(c.isupper() for c in letters) >= 0.75 * len(letters))


def _defines(abbr: str, other: dict) -> bool:
    """True when `other` (a mention) defines `abbr` in brackets right after its own name: its model is
    "Multi-Trait Analysis of GWAS (MTAG)", or its evidence reads "the Freestyle Libre Pro 2 (FSLP; Abbott)"."""
    full = (other.get("model_as_written") or "").strip()
    if not full or norm(full) == norm(abbr) or norm(full)[:1] != norm(abbr)[:1]:
        return False  # an abbreviation starts with its name's first letter (keeps "QIIME2 (DADA2)" apart)
    bracket = r"\(\s*" + re.escape(abbr.strip()) + r"\s*[),;]"
    if re.search(bracket, full):
        return True
    return bool(re.search(re.escape(full) + r"\s*" + bracket, other.get("evidence") or "", re.IGNORECASE))


def _groups(mentions: List[dict]) -> List[List[int]]:
    """Indexes (into `mentions`, all from one paper) grouped into merged items, in first-mention order."""
    parent = list(range(len(mentions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    keys: Dict[Tuple, int] = {}
    for i, m in enumerate(mentions):  # rule 1
        kind, vendor, model = m.get("entity_kind"), norm(m.get("vendor_as_written")), norm(m.get("model_as_written"))
        key = (kind, vendor, "model", model) if model else (kind, vendor, "type", norm(m.get("instrument_type")))
        if not model and (not vendor or not key[3]):
            continue  # no vendor and no model (or no type): nothing identifies the item, keep it separate
        if key in keys:
            union(keys[key], i)
        else:
            keys[key] = i
    for i, m in enumerate(mentions):
        if norm(m.get("vendor_as_written")) or not norm(m.get("model_as_written")):
            continue
        kind, model = m.get("entity_kind"), norm(m.get("model_as_written"))
        named = [j for j, o in enumerate(mentions) if j != i and o.get("entity_kind") == kind
                 and norm(o.get("vendor_as_written")) and norm(o.get("model_as_written")) == model]
        if named:  # rule 2
            union(named[0], i)
            continue
        if _is_abbreviation(m.get("model_as_written")):  # rule 3
            itype = norm(m.get("instrument_type"))
            targets = {find(j) for j, o in enumerate(mentions) if j != i and o.get("entity_kind") == kind
                       and norm(o.get("instrument_type")) == itype and _defines(m["model_as_written"], o)}
            if len(targets) == 1:
                union(targets.pop(), i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(mentions)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def _completeness(m: dict) -> int:
    return sum(bool(norm(m.get(f))) for f in ("vendor_as_written", "model_as_written", "vendor_location_as_written"))


def merge_paper_mentions(mentions: List[dict], model: Optional[str] = None) -> List[dict]:
    """Merge one paper's mentions (rows of the raw mentions table) into one row per item."""
    merged = []
    for group in _groups(mentions):
        rows = [mentions[i] for i in group]
        best = max(rows, key=lambda r: (_completeness(r), -r["mention_index"]))
        row = dict(best)
        for field in FILL_FIELDS:
            if not norm(row.get(field)):
                row[field] = next((r[field] for r in rows if norm(r.get(field))), row.get(field))
        row["usage_role"] = min((r.get("usage_role") for r in rows), key=lambda role: ROLE_RANK.get(role, 9))
        row["merged_mention_indexes"] = sorted(r["mention_index"] for r in rows)
        row["model"] = row.get("model") or model
        merged.append(row)
    return merged


def merge_mentions(mentions: List[dict], model_by_work: Dict[str, str]) -> List[dict]:
    by_work: Dict[str, List[dict]] = {}
    for m in mentions:
        by_work.setdefault(m["work_id"], []).append(m)
    out = []
    for work_id, rows in by_work.items():
        out.extend(merge_paper_mentions(sorted(rows, key=lambda r: r["mention_index"]), model_by_work.get(work_id)))
    return out


def published_papers(works: List[dict], papers: List[dict], merged_mentions: List[dict]) -> List[dict]:
    """Works with full text, joined with their extraction row; mention counts recomputed after merging."""
    extraction = {p["work_id"]: p for p in papers}
    counts: Dict[str, List[int]] = {}
    for m in merged_mentions:
        c = counts.setdefault(m["work_id"], [0, 0])
        c[0] += 1
        c[1] += m.get("entity_kind") in SCORED_KINDS and m.get("usage_role") == "used_in_this_work"
    rows = []
    for work in works:
        paper = extraction.get(work["work_id"])
        if not work.get("acquired") or paper is None or work.get("field") in EXCLUDED_FIELD_NAMES:
            continue
        row = {k: v for k, v in work.items() if k not in DROP_WORK_FIELDS}
        row.update({k: v for k, v in paper.items() if k not in DROP_PAPER_FIELDS})
        row["n_mentions"], row["n_used_instruments"] = counts.get(work["work_id"], [0, 0])
        rows.append(row)
    return rows


def publish_tables(works: List[dict], papers: List[dict], mentions: List[dict]) -> Tuple[List[dict], List[dict]]:
    merged = merge_mentions(mentions, {p["work_id"]: p.get("model") for p in papers})
    pub_papers = published_papers(works, papers, merged)
    kept = {p["work_id"] for p in pub_papers}
    # Merging can fill a row's vendor or type from a duplicate, so the standard names are set from the merged wording.
    taxonomy = Taxonomy.from_repo()
    return pub_papers, [taxonomy.apply(m) for m in merged if m["work_id"] in kept]


def write_published(raw_dir: Path, out_dir: Path) -> Tuple[int, int, int]:
    """Build published papers/mentions parquet files in out_dir from a raw shard table folder."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    read = lambda name: pq.read_table(raw_dir / f"{name}.parquet").to_pylist()  # noqa: E731
    works, papers, mentions = read("works"), read("papers"), read("mentions")
    pub_papers, pub_mentions = publish_tables(works, papers, mentions)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(pub_papers), out_dir / "papers.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(pub_mentions), out_dir / "mentions.parquet", compression="zstd")
    return len(pub_papers), len(mentions), len(pub_mentions)


def upload_shard(api, repo_id: str, year: int, n: int, raw_dir: Path, pub_dir: Path) -> None:
    """One commit per shard: raw tables to raw/, published tables to data/ (replacing the old data/ files)."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    shard = f"shard={n:04d}"
    existing = set(api.list_repo_files(repo_id, repo_type="dataset"))
    ops = [CommitOperationAdd(f"raw/{year}/{shard}/{name}.parquet", str(raw_dir / f"{name}.parquet")) for name in ("works", "papers", "mentions")]
    ops += [CommitOperationAdd(f"data/{year}/{shard}/{name}.parquet", str(pub_dir / f"{name}.parquet")) for name in ("papers", "mentions")]
    if f"data/{year}/{shard}/works.parquet" in existing:
        ops.append(CommitOperationDelete(f"data/{year}/{shard}/works.parquet"))
    api.create_commit(repo_id, ops, repo_type="dataset", commit_message=f"{year} shard {n:04d}: published tables (merged mentions) + raw")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="raw shard tables: <dir>/NNNN/{works,papers,mentions}.parquet")
    parser.add_argument("--out", type=Path, default=None, help="published tables (default: <tables>/../published)")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--hf-repo", default=None, help=f"'auto' for <you>/{DATASET_NAME}")
    parser.add_argument("--shards", default=None, help="comma-separated shard numbers (default: all)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = args.out or args.tables.parent / "published"
    api = target = None
    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()  # uses HF_TOKEN or the saved login
        target = dataset_id(api, args.hf_repo)
    wanted = {int(s) for s in args.shards.split(",")} if args.shards else None
    totals = [0, 0, 0]
    for raw_dir in sorted(p for p in args.tables.iterdir() if p.is_dir() and p.name.isdigit()):
        n = int(raw_dir.name)
        if wanted is not None and n not in wanted:
            continue
        counts = write_published(raw_dir, out / raw_dir.name)
        totals = [a + b for a, b in zip(totals, counts)]
        if api:
            upload_shard(api, target, args.year, n, raw_dir, out / raw_dir.name)
        logger.info("shard %04d: %d papers, %d -> %d mentions%s", n, *counts, " (uploaded)" if api else "")
    logger.info("total: %d papers, %d -> %d mentions", *totals)


if __name__ == "__main__":
    main()
