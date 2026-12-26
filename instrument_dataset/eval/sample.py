"""Build the v1 model-comparison test set: 300 papers with full text (and supplementary files where available).

Strata: field group x publication year (2018-2025), drawn from OpenAlex with a fixed seed, restricted to papers
whose full text is legally fetchable here (PMC Open Access, arXiv). 60 extra papers come from an earlier extraction
("v0", 2018-2025), so the two can be compared on the same papers; its tables are not part of this repository. Mathematics and Computer Science are out of scope.

    python -m instrument_dataset.eval.sample --v0 data/v0 --out data/testset \
        --manifest instrument_dataset/eval/testset_v1/manifest.csv

Texts and PDFs go to --out (not committed); the manifest is committed so the set is reproducible.
To re-download exactly the manifest's papers:

    python -m instrument_dataset.eval.sample --refetch
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from instrument_dataset.fulltext.sources import FullText, arxiv_id_from_work, fetch_arxiv, fetch_pmc, normalize_pmcid
from instrument_dataset.fulltext.text import docx_to_text, methods_excerpt, pdf_to_text

logger = logging.getLogger(__name__)

YEARS = list(range(2018, 2026))
FIELD_GROUPS: Dict[str, List[int]] = {  # OpenAlex field ids
    "medicine_health": [27, 29, 34, 35, 36],  # Medicine, Nursing, Veterinary, Dentistry, Health Professions
    "life_sciences": [11, 13, 24, 28, 30],  # Agri/Bio, Biochem/Genetics, Immunology/Microbiology, Neuroscience, Pharmacology
    "chem_materials": [15, 16, 21, 25],  # Chemical Engineering, Chemistry, Energy, Materials Science
    "engineering_env_earth": [19, 22, 23],  # Earth & Planetary, Engineering, Environmental Science
    "physics": [31],  # Physics & Astronomy
}
ALLOCATION: Dict[tuple, int] = {  # (field group, source) -> papers
    ("medicine_health", "pmc"): 60,
    ("life_sciences", "pmc"): 60,
    ("chem_materials", "pmc"): 36,
    ("chem_materials", "arxiv"): 12,
    ("engineering_env_earth", "pmc"): 32,
    ("engineering_env_earth", "arxiv"): 8,
    ("physics", "arxiv"): 24,
    ("physics", "pmc"): 8,
}
V0_OVERLAP = 60
SOURCE_FILTERS = {"pmc": "has_pmcid:true", "arxiv": "locations.source.id:S4306400194"}
MIN_MAIN_CHARS = 3000  # below this the PDF is a scan, a cover page or broken
SELECT = "id,doi,title,publication_year,type,language,primary_topic,ids,locations"


@dataclass
class ManifestRow:
    key: str
    work_id: str
    doi: Optional[str]
    title: Optional[str]
    year: int
    type: Optional[str]
    language: Optional[str]
    field: Optional[str]
    field_group: str
    source: str
    source_id: str
    in_v0: bool
    license: Optional[str]
    main_pages: int
    main_chars: int
    methods_chars: int
    si_files: int
    si_chars: int
    si_skipped: int


def field_group(field_id: Optional[str]) -> Optional[str]:
    if not field_id:
        return None
    number = int(field_id.rstrip("/").split("/")[-1])
    return next((group for group, ids in FIELD_GROUPS.items() if number in ids), None)


def year_quotas(n: int, years: Sequence[int], seed: str) -> Dict[int, int]:
    """Split n across years as evenly as possible; which years get the remainder is fixed by the seed."""
    base, remainder = divmod(n, len(years))
    lucky = set(random.Random(seed).sample(list(years), remainder))
    return {y: base + (y in lucky) for y in years}


def _openalex_url(params: dict, api_key: Optional[str] = None) -> str:
    """OpenAlex works URL; the free API key (env OPENALEX_API_KEY) is needed for cursor paging."""
    key = api_key if api_key is not None else os.environ.get("OPENALEX_API_KEY")
    query = dict(params, **({"api_key": key} if key else {}))
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(query, safe=":|,./!")


def redact(url: str) -> str:
    return re.sub(r"api_key=[^&]+", "api_key=REDACTED", url)


def _openalex(params: dict) -> dict:
    with urllib.request.urlopen(_openalex_url(params), timeout=90) as response:
        return json.load(response)


def _candidates(group: str, source: str, year: int, n: int) -> List[dict]:
    fields = "|".join(f"fields/{f}" for f in FIELD_GROUPS[group])
    seed = int(hashlib.sha256(f"{group}-{source}-{year}".encode()).hexdigest()[:8], 16)
    k = min(200, 4 * n + 4)
    params = {"filter": f"publication_year:{year},type:article|preprint|review,primary_topic.field.id:{fields},{SOURCE_FILTERS[source]}",
              "sample": str(k), "seed": str(seed), "per_page": str(k), "select": SELECT}
    return _openalex(params)["results"]


def _works_by_id(work_ids: Sequence[str]) -> List[dict]:
    works = []
    for i in range(0, len(work_ids), 50):
        chunk = "|".join(w.split("/")[-1] for w in work_ids[i:i + 50])
        works += _openalex({"filter": f"ids.openalex:{chunk}", "per_page": "50", "select": SELECT})["results"]
    return works


def v0_candidates(v0_dir: Path, n: int, seed: int = 7) -> List[dict]:
    """Random v0 works (status ok) that are in scope and in PMC, in random order."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    table = ds.dataset(v0_dir / "extractions").to_table(columns=["work_id", "status"])
    ids = table.filter(pc.equal(table["status"], "ok"))["work_id"].to_pylist()
    picks = random.Random(seed).sample(ids, min(len(ids), 25 * n))
    works = _works_by_id(picks)
    return [w for w in works if (w.get("ids") or {}).get("pmcid")
            and field_group(((w.get("primary_topic") or {}).get("field") or {}).get("id"))]


def _fetch(s3, work: dict, source: str) -> Optional[FullText]:
    if source == "pmc":
        pmcid = normalize_pmcid((work.get("ids") or {}).get("pmcid"))
        return fetch_pmc(s3, pmcid) if pmcid else None
    arxiv_id = arxiv_id_from_work(work)
    license = next((loc.get("license") for loc in work.get("locations") or [] if "arxiv" in (loc.get("landing_page_url") or "")), None)
    return fetch_arxiv(arxiv_id, license=license) if arxiv_id else None


def _write_texts(paper: FullText, folder: Path, keep_pdf: bool = True) -> Optional[Tuple[str, int, int]]:
    """Write main.txt, si/*.txt (and main.pdf if keep_pdf); return (main_text, pages, si_chars), or None if unusable."""
    main_text, pages = pdf_to_text(paper.main_pdf)
    if len(main_text) < MIN_MAIN_CHARS:
        return None
    (folder / "si").mkdir(parents=True, exist_ok=True)
    if keep_pdf:
        (folder / "main.pdf").write_bytes(paper.main_pdf)
    (folder / "main.txt").write_text(main_text)
    si_chars = 0
    for name, data in paper.supplementary:
        try:
            text = pdf_to_text(data)[0] if name.lower().endswith(".pdf") else docx_to_text(data)
        except Exception:  # corrupt or mislabelled supplementary files are common; skip them, keep the paper
            paper.skipped_supplementary.append(name)
            continue
        si_chars += len(text)
        (folder / "si" / f"{Path(name).name}.txt").write_text(text)
    return main_text, pages, si_chars


def _save(paper: FullText, work: dict, group: str, in_v0: bool, out: Path) -> Optional[ManifestRow]:
    key = work["id"].split("/")[-1]
    written = _write_texts(paper, out / key)
    if written is None:
        return None
    main_text, pages, si_chars = written
    folder = out / key
    methods = methods_excerpt(main_text) or ""
    topic = work.get("primary_topic") or {}
    row = ManifestRow(
        key=key, work_id=work["id"], doi=work.get("doi"), title=work.get("title"), year=work["publication_year"],
        type=work.get("type"), language=work.get("language"), field=(topic.get("field") or {}).get("display_name"),
        field_group=group, source=paper.source, source_id=paper.source_id, in_v0=in_v0, license=paper.license,
        main_pages=pages, main_chars=len(main_text), methods_chars=len(methods), si_files=len(paper.supplementary),
        si_chars=si_chars, si_skipped=len(paper.skipped_supplementary),
    )
    (folder / "meta.json").write_text(json.dumps(asdict(row), indent=2))
    return row


def _fill(s3, cells: Iterable[tuple], out: Path, taken: set) -> List[ManifestRow]:
    """cells: (group, source, in_v0, quota, candidate works). Fetch candidates in order until each quota is met."""
    rows: List[ManifestRow] = []
    for group, source, in_v0, quota, works in cells:
        got = 0
        works = [w for w in works if w["id"] not in taken]
        workers = 1 if source == "arxiv" else 12
        with ThreadPoolExecutor(workers) as pool:
            for i in range(0, len(works), workers):
                if got >= quota:
                    break
                batch = works[i:i + workers]
                for work, paper in zip(batch, pool.map(lambda w: _fetch(s3, w, source), batch)):
                    if got >= quota or paper is None or work["id"] in taken:
                        continue
                    row = _save(paper, work, group, in_v0, out)
                    if row:
                        rows.append(row)
                        taken.add(work["id"])
                        got += 1
        if got < quota:
            logger.warning("%s/%s/v0=%s: only %d of %d papers", group, source, in_v0, got, quota)
    return rows


def build(v0_dir: Path, out: Path, manifest: Path) -> List[ManifestRow]:
    from instrument_dataset.fulltext.s3 import s3_client

    s3 = s3_client(anonymous=True)
    taken: set = set()
    cells = []
    for (group, source), n in ALLOCATION.items():
        for year, quota in year_quotas(n, YEARS, seed=f"{group}-{source}").items():
            if quota:
                cells.append((group, source, False, quota, _candidates(group, source, year, quota)))
    v0_works = v0_candidates(v0_dir, V0_OVERLAP)
    v0_by_group: Dict[str, List[dict]] = {}
    for work in v0_works:
        v0_by_group.setdefault(field_group(work["primary_topic"]["field"]["id"]), []).append(work)
    per_group = year_quotas(V0_OVERLAP, sorted(v0_by_group), seed="v0")
    cells += [(g, "pmc", True, per_group[g], v0_by_group[g]) for g in sorted(v0_by_group)]
    rows = _fill(s3, cells, out, taken)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ManifestRow.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(r) for r in sorted(rows, key=lambda r: (r.field_group, r.year, r.key)))
    return rows


def refetch_target(row: dict) -> Tuple[str, str]:
    """(source, id to fetch) for a manifest row; PMC ids drop the version so the latest version is fetched."""
    if row["source"] == "pmc":
        return "pmc", row["source_id"].split(".")[0]
    return row["source"], row["source_id"]


def refetch(manifest: Path, out: Path) -> List[str]:
    """Re-download the manifest's papers. Returns keys that failed."""
    from instrument_dataset.fulltext.s3 import s3_client

    s3, missing = s3_client(anonymous=True), []
    rows = [r for r in csv.DictReader(manifest.open()) if not (out / r["key"] / "main.txt").exists()]

    def one(row: dict) -> Optional[str]:
        source, source_id = refetch_target(row)
        paper = fetch_pmc(s3, source_id) if source == "pmc" else fetch_arxiv(source_id, license=row["license"] or None)
        return None if paper and _write_texts(paper, out / row["key"]) else row["key"]

    pmc = [r for r in rows if r["source"] == "pmc"]
    with ThreadPoolExecutor(12) as pool:
        missing += [k for k in pool.map(one, pmc) if k]
    missing += [k for k in map(one, [r for r in rows if r["source"] != "pmc"]) if k]
    for key in missing:
        logger.warning("could not refetch %s", key)
    return missing


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v0", type=Path, help="Tables of the earlier extraction; only needed to draw a new test set")
    parser.add_argument("--out", type=Path, default=Path("data/testset"))
    parser.add_argument("--manifest", type=Path, default=Path("instrument_dataset/eval/testset_v1/manifest.csv"))
    parser.add_argument("--refetch", action="store_true", help="Re-download exactly the papers in --manifest instead of sampling")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.refetch:
        missing = refetch(args.manifest, args.out)
        logger.info("refetched into %s; %d papers could not be fetched", args.out, len(missing))
        return
    if args.v0 is None:
        parser.error("drawing a new test set needs --v0; use --refetch to download the existing one")
    rows = build(args.v0, args.out, args.manifest)
    logger.info("test set: %d papers written to %s; manifest %s", len(rows), args.out, args.manifest)


if __name__ == "__main__":
    main()
