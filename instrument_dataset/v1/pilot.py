"""v1 pilot: a uniform random sample of in-scope OpenAlex 2026 works with a PDF link, fetched and extracted.

For each work, every copy is tried in order until one gives a usable PDF:
    PMC Open Access (S3, also gives supplementary files) -> arXiv -> each OpenAlex pdf_url (best OA location first).
Every attempt is logged, so the run measures the real acquisition success rate as well as extraction cost.

    python -m instrument_dataset.v1.pilot --n 10000 --out data/pilot2026
Then extract with the eval batch runner (config haiku_med_full) and build tables with instrument_dataset.v1.tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from instrument_dataset.eval.sample import ManifestRow, _openalex, _write_texts, field_group
from instrument_dataset.fulltext.sources import FullText, arxiv_id_from_work, fetch_arxiv, fetch_pmc, normalize_pmcid
from instrument_dataset.fulltext.text import methods_excerpt
from instrument_dataset.fulltext.web import PoliteFetcher, host_of

logger = logging.getLogger(__name__)

SCOPE_2026 = ("publication_year:2026,type:article|preprint|review,has_pdf_url:true,"  # the pilot's scope
              "primary_topic.domain.id:domains/1|domains/3|domains/4,"
              "primary_topic.field.id:!fields/26,primary_topic.field.id:!fields/17")
SELECT = ("id,doi,title,publication_year,type,language,primary_topic,ids,locations,best_oa_location,"
          "primary_location,open_access,authorships")
ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org"}


def fetch_plan(work: dict) -> List[Tuple[str, str]]:
    plan: List[Tuple[str, str]] = []
    pmcid = normalize_pmcid((work.get("ids") or {}).get("pmcid"))
    if pmcid:
        plan.append(("pmc", pmcid))
    arxiv_id = arxiv_id_from_work(work)
    if arxiv_id:
        plan.append(("arxiv", arxiv_id))
    locations = [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]
    for location in locations:
        url = (location or {}).get("pdf_url")
        if url and host_of(url) not in ARXIV_HOSTS and ("url", url) not in plan:
            plan.append(("url", url))
    return plan


def _license_for(work: dict, url: str) -> Optional[str]:
    for location in [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]:
        if (location or {}).get("pdf_url") == url:
            return location.get("license")
    return (work.get("best_oa_location") or {}).get("license")


def acquire(s3, fetcher: PoliteFetcher, work: dict) -> Tuple[Optional[FullText], List[dict]]:
    attempts: List[dict] = []
    for source, target in fetch_plan(work):
        paper, record = None, {"source": source, "target": target, "ok": False, "error": None}
        try:
            if source == "pmc":
                paper = fetch_pmc(s3, target)
                record["error"] = None if paper else "not_in_pmc_oa"
            elif source == "arxiv":
                paper = fetch_arxiv(target, license=_license_for(work, f"https://arxiv.org/pdf/{target}"))
                record["error"] = None if paper else "arxiv_failed"
            else:
                data, record = fetcher.fetch_pdf(target)
                if data:
                    paper = FullText(source="url", source_id=host_of(target), main_pdf=data, license=_license_for(work, target))
        except Exception as exc:  # one bad source must not stop the others
            record["error"] = type(exc).__name__
        record["ok"] = paper is not None
        attempts.append(record)
        if paper:
            return paper, attempts
    return None, attempts


def sample_works(n: int, seed: int, scope: str = SCOPE_2026) -> List[dict]:
    """Uniform random sample from OpenAlex (its `sample` parameter allows up to 10,000 works)."""
    works: List[dict] = []
    for page in range(1, math.ceil(n / 200) + 1):
        works += _openalex({"filter": scope, "sample": str(n), "seed": str(seed), "per_page": "200",
                            "page": str(page), "select": SELECT})["results"]
    return works[:n]


def _slim(work: dict) -> dict:
    """The OpenAlex metadata kept for the `works` table (see DATASET_SCHEMA.md); no author names."""
    topic = work.get("primary_topic") or {}
    source = (work.get("primary_location") or {}).get("source") or {}
    authorships = work.get("authorships") or []
    institutions = [inst for a in authorships for inst in a.get("institutions") or []]
    first = next((a for a in authorships if a.get("author_position") == "first"), authorships[0] if authorships else {})
    first_countries = [i.get("country_code") for i in first.get("institutions") or [] if i.get("country_code")]
    return {
        "work_id": work["id"], "doi": work.get("doi"), "title": work.get("title"),
        "publication_year": work.get("publication_year"), "publication_date": work.get("publication_date"),
        "type": work.get("type"), "language": work.get("language"),
        "journal_id": source.get("id"), "journal_name": source.get("display_name"), "publisher": source.get("host_organization_name"),
        "oa_status": (work.get("open_access") or {}).get("oa_status"),
        "domain": (topic.get("domain") or {}).get("display_name"), "field": (topic.get("field") or {}).get("display_name"),
        "subfield": (topic.get("subfield") or {}).get("display_name"), "topic": topic.get("display_name"), "topic_id": topic.get("id"),
        "keywords": [k.get("display_name") for k in work.get("keywords") or [] if k.get("display_name")],
        "countries": sorted({i.get("country_code") for i in institutions if i.get("country_code")}),
        "first_author_country": first_countries[0] if first_countries else None,
        "institution_ids": sorted({i.get("id") for i in institutions if i.get("id")}),
        "n_authors": len(authorships),
        "funder_ids": [f.get("id") for f in work.get("funders") or [] if f.get("id")],
        "funder_names": [f.get("display_name") for f in work.get("funders") or [] if f.get("display_name")],
    }


def build(out: Path, n: int, seed: int, workers: int) -> None:
    from instrument_dataset.fulltext.s3 import s3_client

    out.mkdir(parents=True, exist_ok=True)
    works = sample_works(n, seed)
    logger.info("sampled %d works", len(works))
    rows = acquire_works(works, out, workers, s3_client(anonymous=True), PoliteFetcher())
    logger.info("pilot: %d of %d works acquired", len(rows), len(works))


def acquire_works(works: Sequence[dict], out: Path, workers: int, s3, fetcher: PoliteFetcher) -> List[dict]:
    """Fetch full text for `works` into out/papers; write works.jsonl, attempts.jsonl and manifest.csv.

    Each work's outcome is saved in out/results/<key>.json as soon as it is known, so a rerun resumes.
    Returns the manifest rows (one per acquired work).
    """
    out.mkdir(parents=True, exist_ok=True)
    results_dir = out / "results"
    results_dir.mkdir(exist_ok=True)

    def one(work: dict) -> Tuple[dict, Optional[dict], List[dict]]:
        """Acquire one work, or load its saved result: a rerun resumes instead of downloading again."""
        saved = results_dir / f"{work['id'].split('/')[-1]}.json"
        if saved.exists():
            try:
                result = json.loads(saved.read_text())
                return result["work"], result["row"], result["attempts"]
            except (ValueError, KeyError):  # cut off by a kill mid-write: acquire this work again
                saved.unlink()
        try:
            slim, row, attempts = _acquire_and_save(work)
        except Exception as exc:  # never let one paper stop the run
            slim, row, attempts = _slim(work), None, [{"source": "processing", "ok": False, "error": type(exc).__name__}]
        tmp = saved.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"work": slim, "row": row, "attempts": attempts}))
        tmp.replace(saved)  # atomic: a kill never leaves a half-written result
        return slim, row, attempts

    def _acquire_and_save(work: dict) -> Tuple[dict, Optional[dict], List[dict]]:
        paper, attempts = acquire(s3, fetcher, work)
        row = None
        if paper:
            key = work["id"].split("/")[-1]
            written = _write_texts(paper, out / "papers" / key, keep_pdf=False)
            if written:
                main_text, pages, si_chars = written
                row = ManifestRow(
                    key=key, work_id=work["id"], doi=work.get("doi"), title=work.get("title"), year=work["publication_year"],
                    type=work.get("type"), language=work.get("language"),
                    field=((work.get("primary_topic") or {}).get("field") or {}).get("display_name"),
                    field_group=field_group(((work.get("primary_topic") or {}).get("field") or {}).get("id")) or "other",
                    source=paper.source, source_id=paper.source_id, in_v0=False, license=paper.license, main_pages=pages,
                    main_chars=len(main_text), methods_chars=len(methods_excerpt(main_text) or ""),
                    si_files=len(paper.supplementary), si_chars=si_chars, si_skipped=len(paper.skipped_supplementary))
            else:
                attempts[-1].update(ok=False, error="unusable_pdf_text")
        return _slim(work), (asdict(row) if row else None), attempts

    rows: List[dict] = []
    with ThreadPoolExecutor(workers) as pool, (out / "works.jsonl").open("w") as w_out, (out / "attempts.jsonl").open("w") as a_out:
        for i, (slim, row, attempts) in enumerate(pool.map(one, works), 1):
            slim["acquired"] = row is not None
            slim["acquired_from"] = row["source"] if row else None
            w_out.write(json.dumps(slim) + "\n")
            a_out.write(json.dumps({"work_id": slim["work_id"], "attempts": attempts}) + "\n")
            if row:
                rows.append(row)
            if i % 500 == 0:
                logger.info("%d/%d processed, %d acquired", i, len(works), len(rows))
    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ManifestRow.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("data/pilot2026"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.ERROR)
    build(args.out, args.n, args.seed, args.workers)


if __name__ == "__main__":
    main()
