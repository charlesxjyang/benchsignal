"""Fetch a paper's main PDF and supplementary files from open sources reachable without publisher scraping.

Sources:
- PMC Open Access on AWS (s3://pmc-oa-opendata): PDF + JATS XML + supplementary files, with a per-article license.
- arXiv: PDF from arxiv.org (no supplementary files; arXiv asks for at most ~1 request every 3 seconds).

ChemRxiv sits behind a Cloudflare bot challenge, and publisher sites need a dedicated acquisition environment;
neither is handled here.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

PMC_BUCKET = "pmc-oa-opendata"
PMC_MAX_BYTES = 60 * 1024 * 1024  # same cap as web downloads: a 2.1 GB supplementary DOCX once OOM-killed the run
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
USER_AGENT = "instrument-dataset/0.1 (research; non-commercial)"
_ARXIV_ABS = re.compile(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})(v\d+)?", re.I)


@dataclass
class FullText:
    source: str  # "pmc" or "arxiv"
    source_id: str
    main_pdf: bytes
    supplementary: List[Tuple[str, bytes]] = field(default_factory=list)
    license: Optional[str] = None
    skipped_supplementary: List[str] = field(default_factory=list)


def normalize_pmcid(value: Optional[str]) -> Optional[str]:
    """OpenAlex gives `https://www.ncbi.nlm.nih.gov/pmc/articles/6192345`; PMC's bucket wants `PMC6192345`."""
    if not value:
        return None
    tail = value.rstrip("/").split("/")[-1].upper()
    return "PMC" + tail.removeprefix("PMC")


def arxiv_id_from_work(work: dict) -> Optional[str]:
    for location in work.get("locations") or []:
        for url in (location.get("landing_page_url"), location.get("pdf_url")):
            match = _ARXIV_ABS.search(url or "")
            if match:
                return match.group(1) + (match.group(2) or "")
    return None


def supplementary_hrefs(jats_xml: bytes) -> List[str]:
    """File names of <supplementary-material> items, whether the href sits on the element or a child <media>."""
    try:
        root = ET.fromstring(jats_xml)
    except ET.ParseError:
        return []
    hrefs: List[str] = []
    for item in root.iter("supplementary-material"):
        href = item.get(XLINK_HREF) or next((c.get(XLINK_HREF) for c in item.iter() if c.get(XLINK_HREF)), None)
        if href and href not in hrefs:
            hrefs.append(href)
    return hrefs


def fetch_pmc(s3, pmcid: str, supplementary_suffixes: Tuple[str, ...] = (".pdf", ".docx")) -> Optional[FullText]:
    """Latest version of a PMC OA article, or None when it is not in the open-access dataset or has no PDF."""
    from botocore.exceptions import ClientError

    metadata, version = None, None
    for v in range(1, 6):
        try:
            body = s3.get_object(Bucket=PMC_BUCKET, Key=f"metadata/{pmcid}.{v}.json")["Body"].read()
        except ClientError:
            break
        metadata, version = json.loads(body), v
    if not metadata or not metadata.get("pdf_url"):
        return None
    prefix = f"{pmcid}.{version}/"

    def get(name: str) -> bytes:
        return s3.get_object(Bucket=PMC_BUCKET, Key=prefix + name)["Body"].read()

    def too_big(name: str) -> bool:
        return s3.head_object(Bucket=PMC_BUCKET, Key=prefix + name)["ContentLength"] > PMC_MAX_BYTES

    if too_big(f"{pmcid}.{version}.pdf"):
        return None
    paper = FullText(source="pmc", source_id=f"{pmcid}.{version}", main_pdf=get(f"{pmcid}.{version}.pdf"),
                     license=metadata.get("license_code"))
    try:
        hrefs = supplementary_hrefs(get(f"{pmcid}.{version}.xml"))
    except ClientError:
        hrefs = []
    for href in hrefs:
        if href.lower().endswith(supplementary_suffixes):
            try:
                if too_big(href):
                    paper.skipped_supplementary.append(href)
                else:
                    paper.supplementary.append((href, get(href)))
            except ClientError:
                paper.skipped_supplementary.append(href)
        else:
            paper.skipped_supplementary.append(href)
    return paper


_last_arxiv_request = 0.0
_arxiv_lock = threading.Lock()


def fetch_arxiv(arxiv_id: str, license: Optional[str] = None, min_interval_s: float = 3.0) -> Optional[FullText]:
    global _last_arxiv_request
    with _arxiv_lock:  # one request every min_interval_s across all threads
        wait = _last_arxiv_request + min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_arxiv_request = time.monotonic()
    request = urllib.request.Request(f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
    except Exception:
        return None
    return FullText(source="arxiv", source_id=arxiv_id, main_pdf=data, license=license)
