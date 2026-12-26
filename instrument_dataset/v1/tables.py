"""Build v1 paper and mention tables from batch results, verifying each evidence quote against the input text.

    python -m instrument_dataset.v1.tables --manifest data/pilot2026/manifest.csv --papers data/pilot2026/papers \
        --runs data/pilot2026/runs --config haiku_med_full --out data/pilot2026/v1

Papers whose extraction failed (refusal, error, unparseable) are kept with their status, so they count as
"not extracted" rather than "no instruments".
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from instrument_dataset.v1.spec import MENTION_FIELDS, PROMPT_VERSION
from instrument_dataset.v1.verify import EvidenceLocator
from processing.taxonomy import Taxonomy

SCORED_KINDS = {"instrument", "instrument_accessory"}


def _status(result: Optional[dict]) -> str:
    if not result:
        return "missing"
    if result.get("output"):
        return "ok"
    if result.get("status") != "succeeded":
        return result.get("status") or "api_error"
    return {"refusal": "refusal", "max_tokens": "max_tokens"}.get(result.get("stop_reason"), "json_invalid")


def build_tables(manifest_rows: Sequence[dict], results: Dict[str, dict], papers_dir: Path, prompt_version: str,
                 config: str) -> Tuple[List[dict], List[dict]]:
    from instrument_dataset.eval.run_batch import BATCH_PRICES, CONFIGS, config_cost, paper_text

    version = f"v1:{config}:{prompt_version}"
    taxonomy = Taxonomy.from_repo()  # vendor_mapping_dict.json + instrument_mapping_dict.json + rules
    paper_rows, mention_rows = [], []
    for row in manifest_rows:
        result = results.get(row["key"])
        status = _status(result)
        output = (result or {}).get("output") or {}
        mentions = output.get("mentions", [])
        usage = (result or {}).get("usage") or {}
        model = (result or {}).get("model") or CONFIGS[config]["model"]
        cost = config_cost(config, model if model in BATCH_PRICES else CONFIGS[config]["model"], usage) if usage else 0.0
        locator = EvidenceLocator(paper_text(papers_dir, row["key"], CONFIGS[config]["input"])) if mentions else None
        for index, mention in enumerate(mentions):
            match = locator.locate(mention.get("evidence"))
            mention_rows.append(taxonomy.apply({
                "work_id": row["work_id"], "mention_index": index, **{f: mention.get(f) for f in MENTION_FIELDS},
                "evidence_verified": match.verified, "evidence_score": match.score, "model": model,
                "extraction_version": version}))
        paper_rows.append({
            "work_id": row["work_id"], "key": row["key"], "year": int(row["year"]), "field_group": row["field_group"],
            "source": row["source"], "source_id": row["source_id"], "license": row.get("license") or None, "status": status,
            "document_type": output.get("document_type"), "n_mentions": len(mentions),
            "n_used_instruments": sum(m.get("entity_kind") in SCORED_KINDS and m.get("usage_role") == "used_in_this_work" for m in mentions),
            "model": model, "input_tokens": sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
            "output_tokens": usage.get("output_tokens") or 0, "batch_cost_usd": cost, "extraction_version": version,
        })
    return paper_rows, mention_rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--config", default="haiku_med_full")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = list(csv.DictReader(args.manifest.open()))
    results = {r["key"]: r for r in map(json.loads, (args.runs / f"{args.config}.results.jsonl").open())}
    state = json.loads((args.runs / f"{args.config}.batch.json").read_text())
    papers, mentions = build_tables(manifest, results, args.papers, state.get("prompt_version", PROMPT_VERSION), args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(papers), args.out / "papers.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(mentions), args.out / "mentions.parquet", compression="zstd")
    statuses = {s: sum(p["status"] == s for p in papers) for s in sorted({p["status"] for p in papers})}
    print(f"papers {len(papers)} {statuses}; mentions {len(mentions)}, evidence verified "
          f"{sum(m['evidence_verified'] for m in mentions) / max(1, len(mentions)):.1%}; cost ${sum(p['batch_cost_usd'] for p in papers):.2f}")


if __name__ == "__main__":
    main()
