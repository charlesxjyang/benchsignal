"""The 2026 run: OpenAlex articles -> full text -> language model (medium effort, full text) -> tables.

Scope: publication year 2026, OpenAlex type `article` only, a PDF link,
Physical/Life/Health Sciences domains without Mathematics, Computer Science, Nursing and Health Professions.

Works are split into N_SHARDS shards by OpenAlex ID (stable across re-listing). For each shard:
    acquire (resumable) -> submit batches (spend-ledger checked) -> collect when ended
    -> tables with verified evidence -> delete the texts (disk) -> done.
State per shard is in instrument_dataset/v1/run2026_state/. Every step is safe to restart:
submitted batches stay retrievable from the API for 29 days, so a lost machine never costs a second payment.

    python -m instrument_dataset.v1.run2026 enumerate   # list the corpus from OpenAlex into data/run2026/shards
    python -m instrument_dataset.v1.run2026 run         # process shards until all are done
    python -m instrument_dataset.v1.run2026 status
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import json
import logging
import os
import re
import threading
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

# Publication year to process. 2026 is the production run; other years (e.g. 2025) use the same
# scope and pipeline with their own data dir, state dir and HF path. Set PIPELINE_RUN_YEAR=2025 for every command.
YEAR = int(os.environ.get("PIPELINE_RUN_YEAR", "2026"))
# OpenAlex fields left out: Mathematics (26), Computer Science (17), and from shard 0010 on Nursing (29) and
# Health Professions (36). publish.py drops those two fields from the earlier shards.
EXCLUDED_FIELDS = ("fields/26", "fields/17", "fields/29", "fields/36")
SCOPE = ("type:article,has_pdf_url:true,primary_topic.domain.id:domains/1|domains/3|domains/4,"
         + ",".join(f"primary_topic.field.id:!{f}" for f in EXCLUDED_FIELDS))


def in_scope(work: dict) -> bool:
    """The SCOPE field rules applied to an already-listed work (lets a narrowed scope apply without re-listing)."""
    field = ((work.get("primary_topic") or {}).get("field") or {}).get("id") or ""
    return not any(field.endswith("/" + f) for f in EXCLUDED_FIELDS)
# PIPELINE_RUN_MONTHS and PIPELINE_RUN_SHARDS limit a run to part of a year. December 2025 used 12 and 13.
N_SHARDS = int(os.environ.get("PIPELINE_RUN_SHARDS", "96"))
RUN_MONTHS = [int(m) for m in os.environ.get("PIPELINE_RUN_MONTHS", "").split(",") if m.strip()] or list(range(1, 13))
# Extraction config for shards submitted from now on. Haiku 5.5 read shards 0-67 of 2026 and
# GPT-6 Luna (PIPELINE_RUN_CONFIG=luna_med_std) read shards 68-122 and December 2025. Each shard records the config it was submitted with.
CONFIG = os.environ.get("PIPELINE_RUN_CONFIG", "haiku_med_full")
DATA = Path(f"data/run{YEAR}")
STATE = Path(__file__).with_name(f"run{YEAR}_state")
EXPECTED_PAPERS_PER_SHARD = 14_500  # acquired papers per shard so far: 14.1k-14.6k
MAX_IN_FLIGHT = 3  # shards whose batches are submitted but not yet collected
MAX_QUEUED_REQUESTS = 50_000  # cap on requests still processing in the Batches API before another shard is submitted
MONTHLY_CAP_USD = float(os.environ.get("PIPELINE_MONTHLY_CAP_USD", "inf"))  # optional limit per calendar month, all providers
DEFAULT_USD_PER_PAPER = 0.0025  # projected (pre-collect) cost per paper, used until a 2026 shard has been submitted
OPENALEX_DAILY_REQUESTS = int(os.environ.get("OPENALEX_DAILY_REQUESTS", "9000"))  # the key's budget is 10,000 list calls/day


def shard_of(work_id: str) -> int:
    return int(work_id.rstrip("/").split("/")[-1].lstrip("W")) % N_SHARDS


def month_slices(year: int, months: Sequence[int] = tuple(range(1, 13))) -> List[Tuple[str, str]]:
    return [(f"{year}-{m:02d}-01", f"{year}-{m:02d}-{calendar.monthrange(year, m)[1]:02d}") for m in months]


def shard_numbers(shards_dir: Optional[Path] = None, state_dir: Optional[Path] = None) -> List[int]:
    """Every listed shard: 0000-0095 from the first listing, then any top-up shards (0096 on) of newly indexed works.
    With the default dirs, shards that have a committed state file count too (their listing may be gone after a lost
    machine; done shards no longer need it)."""
    if shards_dir is None:
        shards_dir, state_dir = DATA / "shards", state_dir or STATE
    found = {int(p.name.split(".")[0]) for p in shards_dir.glob("[0-9][0-9][0-9][0-9].works.jsonl.gz")}
    if state_dir is not None:
        found |= {int(p.stem) for p in state_dir.glob("[0-9][0-9][0-9][0-9].json")}
    return sorted(found) or list(range(N_SHARDS))


def write_shards(works: Iterable[dict], out: Path, n_shards: int = N_SHARDS, first: int = 0) -> Dict[int, int]:
    """Split works by OpenAlex ID into shard files numbered first .. first + n_shards - 1."""
    out.mkdir(parents=True, exist_ok=True)
    handles = {first + i: gzip.open(out / f"{first + i:04d}.works.jsonl.gz", "wt") for i in range(n_shards)}
    counts = {first + i: 0 for i in range(n_shards)}
    try:
        for work in works:
            i = first + int(work["id"].rstrip("/").split("/")[-1].lstrip("W")) % n_shards
            handles[i].write(json.dumps(work) + "\n")
            counts[i] += 1
    finally:
        for handle in handles.values():
            handle.close()
    return counts


def next_actions(states: Dict[int, dict], ended: Set[int], max_in_flight: int,
                 last_shard: Optional[int] = None) -> Tuple[List[int], Optional[int]]:
    """Which submitted shards to finalize now, and which shard (if any) to acquire next (never one past last_shard)."""
    finalize = sorted(n for n, s in states.items() if s["stage"] == "submitted" and n in ended)
    in_flight = sum(s["stage"] == "submitted" for s in states.values()) - len(finalize)
    if in_flight >= max_in_flight:
        return finalize, None
    order = {"acquired": 0, "acquiring": 1, "new": 2}
    pending = sorted((order[s["stage"]], n) for n, s in states.items()
                     if s["stage"] in order and (last_shard is None or n <= last_shard))
    return finalize, (pending[0][1] if pending else None)


# ---------------------------------------------------------------- enumerate

def seconds_until_utc_midnight(now: datetime) -> int:
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int((tomorrow - now).total_seconds())


class DailyBudget:
    """A per-UTC-day request allowance, persisted so restarts keep the count. When it runs out, take() waits for the reset."""

    def __init__(self, path: Path, limit: int, now=lambda: datetime.now(timezone.utc), sleep=time.sleep):
        self.path, self.limit, self.now, self.sleep = path, limit, now, sleep
        self._lock = threading.Lock()

    def _load(self) -> dict:
        today = self.now().date().isoformat()
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        return data if data.get("date") == today else {"date": today, "used": 0}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))

    def take(self) -> None:
        with self._lock:  # other threads wait too while the budget is spent
            while True:
                data = self._load()
                if data["used"] < self.limit:
                    data["used"] += 1
                    self._save(data)
                    return
                wait = seconds_until_utc_midnight(self.now()) + 60
                logger.warning("OpenAlex daily budget (%d requests) used up; waiting %.1f h for the reset", self.limit, wait / 3600)
                self.sleep(wait)

    def exhaust(self) -> None:
        """The server says today's budget is gone (other clients share the key): stop until the reset."""
        with self._lock:
            data = self._load()
            data["used"] = max(data["used"], self.limit)
            self._save(data)


_BUDGET: Optional[DailyBudget] = None


def _default_budget() -> DailyBudget:
    global _BUDGET
    if _BUDGET is None:
        _BUDGET = DailyBudget(DATA / "openalex_budget.json", OPENALEX_DAILY_REQUESTS)
    return _BUDGET


def _openalex(params: dict, budget: Optional[DailyBudget] = None, opener=urllib.request.urlopen) -> dict:
    from instrument_dataset.eval.sample import _openalex_url, redact

    budget = budget or _default_budget()
    url = _openalex_url(params)
    attempt = 0
    while attempt < 10:
        budget.take()
        try:
            with opener(url, timeout=120) as response:
                return json.load(response)
        except Exception as exc:  # OpenAlex is free; retrying a metadata page costs nothing
            code = getattr(exc, "code", None)
            if code == 401:  # e.g. cursor paging without OPENALEX_API_KEY: retrying won't help
                raise RuntimeError("OpenAlex refused the request (401): is OPENALEX_API_KEY set?") from exc
            if code == 429:
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")
                except Exception:
                    pass
                retry_after = int(float((getattr(exc, "headers", None) or {}).get("retry-after", "5") or 5))
                if "daily_budget" in body or retry_after > 600:
                    budget.exhaust()  # the next take() waits for midnight UTC; this is not a failed attempt
                    continue
                time.sleep(min(max(retry_after, 1), 120))  # per-second limit: brief pause
                continue
            attempt += 1
            wait = min(120, 5 * 2 ** attempt)
            logger.warning("OpenAlex request failed (%s); retrying in %ds", exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"OpenAlex request kept failing: {redact(url)[:300]}")


def _iter_pages(start: str, end: str, cursor: str = "*") -> Iterable[Tuple[List[dict], Optional[str]]]:
    """Yield (works, next_cursor) per page of a date slice, starting at `cursor`."""
    from instrument_dataset.v1.pilot import SELECT as PILOT_SELECT

    select = PILOT_SELECT + ",publication_date,funders,keywords"  # extra metadata for the works table
    while cursor:
        page = _openalex({"filter": f"{SCOPE},from_publication_date:{start},to_publication_date:{end}", "per_page": "200",
                          "cursor": cursor, "select": select})
        if not page["results"]:
            return
        cursor = page["meta"].get("next_cursor")
        yield page["results"], cursor


def list_slice(slice_: Tuple[str, str], tmp: Path, pages=_iter_pages) -> int:
    """List one date slice into tmp/<start>.jsonl.gz, checkpointing the cursor after every page so a restart resumes."""
    path = tmp / f"{slice_[0]}.jsonl.gz"
    if path.exists():
        return -1
    part, checkpoint = path.with_suffix(".part"), tmp / f"{slice_[0]}.cursor.json"
    cursor, n, offset = "*", 0, 0
    if checkpoint.exists() and part.exists():
        saved = json.loads(checkpoint.read_text())
        cursor, n, offset = saved["cursor"], saved["n"], saved["offset"]
    with open(part, "r+b" if offset else "wb") as raw:
        raw.truncate(offset)  # drop anything written after the last checkpoint
        raw.seek(offset)
        for works, next_cursor in (pages(slice_[0], slice_[1], cursor) if cursor else ()):
            with gzip.GzipFile(fileobj=raw, mode="wb") as member:  # one gzip member per page; gzip readers concatenate them
                for work in works:
                    member.write((json.dumps(work) + "\n").encode())
            raw.flush()
            n, offset = n + len(works), raw.tell()
            checkpoint.write_text(json.dumps({"cursor": next_cursor, "n": n, "offset": offset}))
    part.rename(path)
    checkpoint.unlink(missing_ok=True)
    logger.info("listed %s..%s: %d works", *slice_, n)
    return n


def enumerate_corpus(out: Path = DATA / "shards", parallel: int = 3) -> Dict[int, int]:
    if (out / "_complete.json").exists():
        logger.info("corpus already listed: %s", json.loads((out / "_complete.json").read_text()))
        return {}
    slices = month_slices(YEAR, RUN_MONTHS)
    tmp = out / "_slices"
    tmp.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(lambda slice_: list_slice(slice_, tmp), slices))

    def all_works() -> Iterable[dict]:
        seen: Set[str] = set()
        for slice_ in slices:
            with gzip.open(tmp / f"{slice_[0]}.jsonl.gz", "rt") as handle:
                for line in handle:
                    work = json.loads(line)
                    if work["id"] not in seen:
                        seen.add(work["id"])
                        yield work

    counts = write_shards(all_works(), out)
    (out / "_complete.json").write_text(json.dumps({"works": sum(counts.values()), "shards": len(counts), "months": RUN_MONTHS,
                                                     "listed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    shutil.rmtree(tmp)
    return counts


TOPUP_WORKS_PER_SHARD = 18_500  # about the size of a first-listing shard (~18.4k works listed, ~14k with full text)
TOPUP_LAST_DATE = os.environ.get("PIPELINE_TOPUP_LAST_DATE", f"{YEAR}-11-30")


def topup_corpus(out: Path = DATA / "shards", parallel: int = 3, round_: int = 1, pages=None) -> Dict[int, int]:
    """List the scope again and put works not in any existing shard (newly indexed by OpenAlex) into new shards
    numbered after the existing ones. Same SCOPE (article, PDF link, domains, excluded fields) as the first listing,
    for works published up to TOPUP_LAST_DATE (Nov 30; works published in December are not topped up)."""
    marker = out / f"_topup{round_}.json"
    if marker.exists():
        logger.info("top-up %d already listed: %s", round_, json.loads(marker.read_text()))
        return {}
    existing = shard_numbers(out)
    known: Set[str] = set()
    for n in existing:
        with gzip.open(out / f"{n:04d}.works.jsonl.gz", "rt") as handle:
            known.update(json.loads(line)["id"] for line in handle)
    slices = [(start, min(end, TOPUP_LAST_DATE)) for start, end in month_slices(YEAR) if start <= TOPUP_LAST_DATE]
    tmp = out / f"_topup{round_}_slices"
    tmp.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(lambda slice_: list_slice(slice_, tmp, pages or _iter_pages), slices))

    def new_works() -> Iterable[dict]:
        seen: Set[str] = set()
        for slice_ in slices:
            with gzip.open(tmp / f"{slice_[0]}.jsonl.gz", "rt") as handle:
                for line in handle:
                    work = json.loads(line)
                    if work["id"] not in known and work["id"] not in seen:
                        seen.add(work["id"])
                        yield work

    n_new = sum(1 for _ in new_works())
    n_shards = max(1, -(-n_new // TOPUP_WORKS_PER_SHARD))
    counts = write_shards(new_works(), out, n_shards, first=max(existing) + 1) if n_new else {}
    marker.write_text(json.dumps({"new_works": n_new, "shards": sorted(counts), "already_listed": len(known),
                                  "listed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    shutil.rmtree(tmp)
    logger.info("top-up %d: %d newly indexed works in %d new shards", round_, n_new, len(counts))
    return counts


RELISTING = "_relisting.json"  # present while relist_topup is still writing shards: the run must not stop early


def known_work_ids_from_hf(repo_id: str, shards: Iterable[int]) -> Set[str]:
    """Work IDs already in finished shards, read from their raw works tables on Hugging Face."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    known: Set[str] = set()
    for n in shards:
        path = hf_hub_download(repo_id, f"raw/{YEAR}/shard={n:04d}/works.parquet", repo_type="dataset")
        known.update(pq.read_table(path, columns=["work_id"]).column("work_id").to_pylist())
    return known


def _write_shard_file(out: Path, n: int, works: List[dict]) -> None:
    tmp = out / f"{n:04d}.works.jsonl.gz.tmp"
    with gzip.open(tmp, "wt") as handle:
        for work in works:
            handle.write(json.dumps(work) + "\n")
    tmp.rename(out / f"{n:04d}.works.jsonl.gz")  # the run only sees complete shard files


def relist_topup(out: Path, known: Set[str], first: int, per_shard: int = TOPUP_WORKS_PER_SHARD, parallel: int = 3,
                 pages=None, round_: int = 1) -> Dict[int, int]:
    """Rebuild top-up shards after their listing was lost with the machine: list the same SCOPE up to TOPUP_LAST_DATE
    again and write works in no finished shard (`known`) into shards first, first+1, ..., each written as soon as it
    has `per_shard` works so acquisition can start before the listing ends. Resumable: works in shard files already
    written are skipped. Slices are emitted in date order, so a restart rebuilds the same shards."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"_topup{round_}.json"
    if marker.exists():
        logger.info("top-up %d already listed: %s", round_, json.loads(marker.read_text()))
        return {}
    (out / RELISTING).write_text(json.dumps({"first": first, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    taken: Set[str] = set()
    written = sorted(int(p.name.split(".")[0]) for p in out.glob("[0-9][0-9][0-9][0-9].works.jsonl.gz") if int(p.name[:4]) >= first)
    for n in written:
        with gzip.open(out / f"{n:04d}.works.jsonl.gz", "rt") as handle:
            taken.update(json.loads(line)["id"] for line in handle)
    slices = [(start, min(end, TOPUP_LAST_DATE)) for start, end in month_slices(YEAR) if start <= TOPUP_LAST_DATE]
    tmp = out / f"_topup{round_}_slices"
    tmp.mkdir(parents=True, exist_ok=True)
    counts: Dict[int, int] = {}
    next_n, buffer, seen = (max(written) + 1 if written else first), [], set()
    with ThreadPoolExecutor(parallel) as pool:
        listed = [pool.submit(list_slice, slice_, tmp, pages or _iter_pages) for slice_ in slices]
        for slice_, future in zip(slices, listed):
            future.result()
            with gzip.open(tmp / f"{slice_[0]}.jsonl.gz", "rt") as handle:
                for line in handle:
                    work = json.loads(line)
                    if work["id"] in known or work["id"] in taken or work["id"] in seen:
                        continue
                    seen.add(work["id"])
                    buffer.append(work)
                    if len(buffer) >= per_shard:
                        _write_shard_file(out, next_n, buffer)
                        counts[next_n], next_n, buffer = len(buffer), next_n + 1, []
                        logger.info("relist: wrote shard %d", next_n - 1)
    if buffer:
        _write_shard_file(out, next_n, buffer)
        counts[next_n] = len(buffer)
    all_shards = sorted(set(written) | set(counts))
    marker.write_text(json.dumps({"new_works": len(taken) + len(seen), "shards": all_shards, "already_listed": len(known),
                                  "relisted": True, "listed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    (out / RELISTING).unlink(missing_ok=True)
    shutil.rmtree(tmp)
    logger.info("relist: %d new works in shards %s", len(taken) + len(seen), all_shards)
    return counts


# ---------------------------------------------------------------- state

def load_state(n: int) -> dict:
    path = STATE / f"{n:04d}.json"
    return json.loads(path.read_text()) if path.exists() else {"shard": n, "stage": "new"}


def save_state(n: int, state: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (STATE / f"{n:04d}.json").write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def _work_dir(n: int) -> Path:
    return DATA / "work" / f"{n:04d}"


# ---------------------------------------------------------------- per-shard steps

def acquire_shard(n: int, workers: int, s3, fetcher) -> None:
    from instrument_dataset.v1.pilot import acquire_works

    state = load_state(n)
    state["stage"] = "acquiring"
    save_state(n, state)
    with gzip.open(DATA / "shards" / f"{n:04d}.works.jsonl.gz", "rt") as handle:
        listed = [json.loads(line) for line in handle]
    works = [w for w in listed if in_scope(w)]
    started = time.time()
    rows = acquire_works(works, _work_dir(n), workers, s3, fetcher)
    state.update(stage="acquired", works=len(works), excluded_by_field=len(listed) - len(works), scope=SCOPE, acquired=len(rows), acquire_minutes=round((time.time() - started) / 60, 1))
    save_state(n, state)
    logger.info("shard %d: acquired %d of %d works in %.0f min", n, len(rows), len(works), state["acquire_minutes"])


def submit_shard(n: int, max_usd: float) -> None:
    from instrument_dataset.eval.run_batch import submit

    state, work = load_state(n), _work_dir(n)
    if not state.get("acquired"):
        state["stage"] = "done"
        save_state(n, state)
        return
    submit([CONFIG], work / "manifest.csv", work / "papers", work / "runs", max_usd)
    batch_state = json.loads((work / "runs" / f"{CONFIG}.batch.json").read_text())
    state.update(stage="submitted", config=CONFIG, batch_ids=batch_state["batch_ids"], prompt_version=batch_state["prompt_version"])
    save_state(n, state)


def shard_config(state: dict) -> str:
    return state.get("config") or "haiku_med_full"  # the first shards carry no config: all Haiku


class StandardWorkers:
    """Standard-API shards are processed by a background thread (run_batch.collect sends the requests, resumably), so the
    next shard can be acquired meanwhile. One such shard runs at a time: they share the account's per-minute limit."""

    def __init__(self, collect=None):
        import threading

        self.threads: Dict[int, "threading.Thread"] = {}
        self.errors: Dict[int, str] = {}
        self._collect = collect

    def ensure(self, n: int, config: str) -> None:
        import threading

        if n in self.threads and (self.threads[n].is_alive() or n not in self.errors):
            return

        def work() -> None:
            try:
                collect = self._collect
                if collect is None:
                    from instrument_dataset.eval.run_batch import collect
                collect([config], _work_dir(n) / "runs")
                self.errors.pop(n, None)
            except BaseException as exc:  # SystemExit included: report it, retry on the next loop
                self.errors[n] = repr(exc)
                logger.warning("shard %d: standard-API worker stopped: %r", n, exc)

        self.errors.pop(n, None)
        self.threads[n] = threading.Thread(target=work, name=f"shard-{n}", daemon=True)
        self.threads[n].start()

    def ended(self, n: int) -> bool:
        thread = self.threads.get(n)
        return thread is not None and not thread.is_alive() and n not in self.errors

    def busy(self) -> bool:
        return any(t.is_alive() for t in self.threads.values())


def queue_has_room(queued: int, need: int, cap: int) -> bool:
    """Submit another shard only if the Batches API queue stays under the cap (an oversized shard may go into an empty queue)."""
    return queued == 0 or queued + need <= cap


def queued_requests(states: Dict[int, dict]) -> int:
    from instrument_dataset.eval.run_batch import processing_requests

    return sum(processing_requests(shard_config(s), s["batch_ids"]) for s in states.values() if s["stage"] == "submitted")


def finalize_shard(n: int, upload) -> None:
    """Collect results, build tables (evidence verified against the texts), upload, then delete the texts."""
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    from instrument_dataset.eval.run_batch import collect
    from instrument_dataset.v1.tables import build_tables

    state, work = load_state(n), _work_dir(n)
    runs, config = work / "runs", shard_config(state)
    collect([config], runs, poll_s=60)
    manifest = list(csv.DictReader((work / "manifest.csv").open()))
    results = {r["key"]: r for r in map(json.loads, (runs / f"{config}.results.jsonl").open())}
    papers, mentions = build_tables(manifest, results, work / "papers", state["prompt_version"], config)
    works = [json.loads(line) for line in (work / "works.jsonl").open()]
    attempts = {a["work_id"]: a["attempts"] for a in map(json.loads, (work / "attempts.jsonl").open())}
    for w in works:
        last = (attempts.get(w["work_id"]) or [{}])[-1]
        w["acquisition_error"] = None if w["acquired"] else (last.get("error") or "no_fetchable_location")
    tables = DATA / "tables" / f"{n:04d}"
    tables.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(papers), tables / "papers.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(mentions), tables / "mentions.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(works), tables / "works.parquet", compression="zstd")
    uploaded = upload(tables, n) if upload else False
    shutil.rmtree(work / "papers", ignore_errors=True)
    shutil.rmtree(work / "results", ignore_errors=True)
    state.update(stage="done", extracted_ok=sum(p["status"] == "ok" for p in papers), mentions=len(mentions),
                 cost_usd=round(sum(p["batch_cost_usd"] for p in papers), 2), uploaded=bool(uploaded))
    save_state(n, state)
    logger.info("shard %d: done (%d ok, %d mentions, $%.2f, uploaded=%s)", n, state["extracted_ok"], len(mentions), state["cost_usd"], uploaded)


def hf_uploader(repo_id: Optional[str]):
    """Upload a shard's tables to a private Hugging Face dataset repo, if one is configured."""
    if not repo_id:
        return None
    from huggingface_hub import HfApi

    from instrument_dataset.v1.publish import dataset_id

    api = HfApi()  # uses HF_TOKEN or the saved login
    try:
        repo_id = dataset_id(api, repo_id)
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    except Exception as exc:  # a bad token must not stop the run: results stay local and in the Batch API
        logger.warning("Hugging Face unavailable (%s); continuing without uploads", exc)
        return None
    logger.info("uploading shard tables to private dataset %s", repo_id)

    def upload(folder: Path, n: int) -> bool:
        """Raw tables to raw/<year>/, published tables (full-text papers, merged mentions) to data/<year>/."""
        from instrument_dataset.v1.publish import upload_shard, write_published

        try:
            published = DATA / "published" / f"{n:04d}"
            write_published(folder, published)
            upload_shard(api, repo_id, YEAR, n, folder, published)
            return True
        except Exception as exc:  # keep the local tables; upload can be retried later
            logger.warning("shard %d: upload failed: %s", n, exc)
            return False

    return upload


def month_committed_usd(ledger: Path, month: str) -> float:
    """Spend committed in a calendar month ("2026-11"): actual cost of collected runs, projection for runs not yet collected."""
    projected: Dict[str, float] = {}
    actual: Dict[str, float] = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row.get("projected_usd") is not None and row["at"].startswith(month):
                projected[row["run_id"]] = row["projected_usd"]
            if row.get("actual_usd") is not None:
                actual[row["run_id"]] = row["actual_usd"]
    return sum(actual.get(run_id, usd) for run_id, usd in projected.items())


def projected_usd_per_paper(ledger: Path) -> float:
    rates = []
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            what = row.get("what", "")
            if row.get("projected_usd") and re.search(r"data/run\d{4}/", what) and "(" in what:
                papers = int(what.split("(")[1].split()[0])
                rates.append(row["projected_usd"] / max(papers, 1))
    return max(rates[-5:]) if rates else DEFAULT_USD_PER_PAPER


def within_monthly_cap(committed: float, next_usd: float, cap: float) -> bool:
    return committed + next_usd <= cap


def run(workers: int, max_usd_per_shard: float, poll_s: int, hf_repo: Optional[str], max_queued: int = MAX_QUEUED_REQUESTS,
        last_shard: Optional[int] = None, monthly_cap: float = MONTHLY_CAP_USD) -> None:
    from instrument_dataset.eval.run_batch import SubmitThrottled, batches_ended, is_standard
    from instrument_dataset.fulltext.s3 import s3_client
    from instrument_dataset.fulltext.web import PoliteFetcher

    if not (DATA / "shards" / "_complete.json").exists():
        raise SystemExit("List the corpus first: python -m instrument_dataset.v1.run2026 enumerate")
    s3, fetcher, upload = s3_client(anonymous=True), PoliteFetcher(), hf_uploader(hf_repo)
    workers_std = StandardWorkers()
    waiting_for_month = None
    while True:
        states = {n: load_state(n) for n in shard_numbers()}
        states = {n: s for n, s in states.items() if s["stage"] != "new" or (DATA / "shards" / f"{n:04d}.works.jsonl.gz").exists()}  # relist-topup may still be writing it
        ended = set()
        for n, s in states.items():
            if s["stage"] != "submitted":
                continue
            if is_standard(shard_config(s)):
                workers_std.ensure(n, shard_config(s))  # (re)starts the worker after a restart or an error
                if workers_std.ended(n):
                    ended.add(n)
            elif batches_ended(shard_config(s), s["batch_ids"]):
                ended.add(n)
        finalize, acquire = next_actions(states, ended, MAX_IN_FLIGHT, last_shard)
        for n in finalize:
            finalize_shard(n, upload)
        if acquire is not None:
            from instrument_dataset.eval.spend import LEDGER
            month = datetime.now(timezone.utc).strftime("%Y-%m")
            committed = month_committed_usd(LEDGER, month)
            papers = load_state(acquire).get("acquired") or EXPECTED_PAPERS_PER_SHARD
            next_usd = papers * projected_usd_per_paper(LEDGER)
            from instrument_dataset.eval.spend import budget_usd, ledger_spent
            if ledger_spent(LEDGER) + next_usd > budget_usd():
                if not any(load_state(n)["stage"] == "submitted" for n in shard_numbers()):
                    logger.info("cumulative budget reached: $%.2f spent, next shard %d needs ~$%.2f (PIPELINE_BUDGET_USD $%.0f); stopping",
                                ledger_spent(LEDGER), acquire, next_usd, budget_usd())
                    return
                acquire = None  # collect what is in flight, then stop
        if acquire is not None:
            if not within_monthly_cap(committed, next_usd, monthly_cap):
                # Downloading is free: get the next shard ready, then wait for the next calendar month's cap.
                if states[acquire]["stage"] != "acquired":
                    acquire_shard(acquire, workers, s3, fetcher)
                if month != waiting_for_month:
                    waiting_for_month = month
                    logger.info("monthly cap reached: $%.2f committed in %s, next shard %d needs ~$%.2f (cap $%.0f); "
                                "waiting for next month", committed, month, acquire, next_usd, monthly_cap)
                time.sleep(poll_s)
                continue
        if acquire is not None:
            if states[acquire]["stage"] != "acquired":
                acquire_shard(acquire, workers, s3, fetcher)
            if is_standard(CONFIG) and any(s["stage"] == "submitted" and is_standard(shard_config(s)) for s in map(load_state, shard_numbers())):
                time.sleep(poll_s)  # the next shard is acquired; it is sent when the running one finishes
                continue
            queued, need = queued_requests(states), load_state(acquire).get("acquired", 0)
            if not queue_has_room(queued, need, max_queued):
                logger.info("Batches queue has %d requests processing; holding shard %d (%d requests) until it drains", queued, acquire, need)
                time.sleep(poll_s)
                continue
            try:
                submit_shard(acquire, max_usd_per_shard)
            except SubmitThrottled as throttled:  # nothing created or charged for the rest; progress is saved
                wait = min(max(throttled.retry_after, 60), 3600)
                logger.warning("shard %d: Batches API rate limit; resuming the remaining chunks in %ds", acquire, wait)
                time.sleep(wait)
            continue
        scope = [s for n, s in states.items() if last_shard is None or n <= last_shard]
        if not finalize and all(s["stage"] == "done" for s in scope) and not (DATA / "shards" / RELISTING).exists():
            logger.info("all %d shards done%s", len(scope), "" if last_shard is None else f" (stopped after shard {last_shard})")
            return
        if not finalize:
            time.sleep(poll_s)


def status() -> None:
    states = [load_state(n) for n in shard_numbers()]
    stages: Dict[str, int] = {}
    for s in states:
        stages[s["stage"]] = stages.get(s["stage"], 0) + 1
    done = [s for s in states if s["stage"] == "done"]
    print(f"stages: {stages}")
    print(f"works listed in acquired shards: {sum(s.get('works', 0) for s in states):,}; acquired {sum(s.get('acquired', 0) for s in states):,}; "
          f"extracted ok (done shards) {sum(s.get('extracted_ok', 0) for s in done):,}; mentions {sum(s.get('mentions', 0) for s in done):,}; "
          f"cost (done shards) ${sum(s.get('cost_usd', 0) for s in done):.2f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["enumerate", "topup", "relist-topup", "run", "status"])
    parser.add_argument("--first", type=int, default=None, help="relist-topup: first shard number to write")
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--max-usd-per-shard", type=float, default=60.0)
    parser.add_argument("--poll-s", type=int, default=120)
    parser.add_argument("--max-queued", type=int, default=MAX_QUEUED_REQUESTS, help="Batches API queue cap (requests processing)")
    parser.add_argument("--monthly-cap-usd", type=float, default=MONTHLY_CAP_USD,
                        help="Stop before a shard would push this calendar month's committed API spend past this")
    parser.add_argument("--last-shard", type=int, default=None, help="Pause point: never acquire or submit shards above this number")
    parser.add_argument("--hf-repo", default=None, help="Private Hugging Face dataset repo for shard tables: user/name, or 'auto' for the published dataset (publish.DATASET_NAME)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.ERROR)
    if args.command == "enumerate":
        enumerate_corpus()
    elif args.command == "topup":
        topup_corpus()
    elif args.command == "relist-topup":
        from huggingface_hub import HfApi

        from instrument_dataset.v1.publish import dataset_id
        repo = dataset_id(HfApi(), args.hf_repo or "auto")
        done = [n for n in shard_numbers() if load_state(n)["stage"] == "done"]
        first = args.first if args.first is not None else max(done) + 1
        known = known_work_ids_from_hf(repo, done)  # every finished shard, including rebuilt ones finished before a restart
        logger.info("relist: %d works already in %d finished shards; writing new shards from %d", len(known), len(done), first)
        relist_topup(DATA / "shards", known, first)
    elif args.command == "run":
        run(args.workers, args.max_usd_per_shard, args.poll_s, args.hf_repo, args.max_queued, args.last_shard, args.monthly_cap_usd)
    else:
        status()


if __name__ == "__main__":
    main()
