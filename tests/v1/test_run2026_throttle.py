"""Tests for the 2026 driver's rate limiting: OpenAlex daily budget, resumable listing, Batch queue headroom."""

import gzip
import io
import json
import urllib.error
from datetime import datetime, timezone

import pytest

from instrument_dataset.v1 import run2026
from instrument_dataset.v1.run2026 import DailyBudget, list_slice, queue_has_room, seconds_until_utc_midnight


class Clock:
    def __init__(self, now):
        self.now = now
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now = datetime(2026, 11, 25, 0, 1, tzinfo=timezone.utc)  # sleeping carries us past midnight


def test_seconds_until_utc_midnight():
    assert seconds_until_utc_midnight(datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc)) == 3600


def test_daily_budget_waits_for_reset_and_persists(tmp_path):
    clock = Clock(datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc))
    budget = DailyBudget(tmp_path / "b.json", limit=2, now=clock, sleep=clock.sleep)
    budget.take(), budget.take()
    assert clock.slept == []
    again = DailyBudget(tmp_path / "b.json", limit=2, now=clock, sleep=clock.sleep)  # a restart keeps the count
    again.take()
    assert clock.slept == [3600 + 60]
    assert json.loads((tmp_path / "b.json").read_text()) == {"date": "2026-11-25", "used": 1}


def test_daily_budget_exhaust_marks_today_used_up(tmp_path):
    clock = Clock(datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc))
    budget = DailyBudget(tmp_path / "b.json", limit=5, now=clock, sleep=clock.sleep)
    budget.exhaust()
    budget.take()
    assert len(clock.slept) == 1


def _http_429(body):
    return urllib.error.HTTPError("u", 429, "Too Many Requests", {"retry-after": "59000"}, io.BytesIO(json.dumps(body).encode()))


def test_openalex_daily_budget_429_waits_for_reset_instead_of_failing(tmp_path, monkeypatch):
    clock = Clock(datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc))
    budget = DailyBudget(tmp_path / "b.json", limit=100, now=clock, sleep=clock.sleep)
    responses = [_http_429({"reason": "daily_budget"}), io.BytesIO(b'{"results": []}')]

    def opener(url, timeout):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(run2026.time, "sleep", lambda s: pytest.fail("must not burn retries on a daily-budget 429"))
    assert run2026._openalex({"filter": "x"}, budget=budget, opener=opener) == {"results": []}
    assert len(clock.slept) == 1  # waited until the reset


def _pages(pages, fail_after=None):
    def iter_pages(start, end, cursor):
        index = 0 if cursor == "*" else int(cursor)
        for i in range(index, len(pages)):
            if fail_after is not None and i == fail_after:
                raise RuntimeError("connection dropped")
            yield pages[i], (str(i + 1) if i + 1 < len(pages) else None)
    return iter_pages


def test_list_slice_resumes_from_saved_cursor_without_duplicates(tmp_path):
    pages = [[{"id": f"W{p}{i}"} for i in range(3)] for p in range(4)]
    with pytest.raises(RuntimeError):
        list_slice(("2026-09-01", "2026-09-30"), tmp_path, _pages(pages, fail_after=2))
    calls = []

    def counting(start, end, cursor):
        calls.append(cursor)
        yield from _pages(pages)(start, end, cursor)

    assert list_slice(("2026-09-01", "2026-09-30"), tmp_path, counting) == 12
    assert calls == ["2"]  # resumed at page 3; pages 1-2 were not fetched again
    with gzip.open(tmp_path / "2026-09-01.jsonl.gz", "rt") as handle:
        ids = [json.loads(line)["id"] for line in handle]
    assert ids == [w["id"] for page in pages for w in page]
    assert not (tmp_path / "2026-09-01.cursor.json").exists()


def test_list_slice_discards_a_part_file_without_checkpoint(tmp_path):
    (tmp_path / "2026-10-01.jsonl.part").write_bytes(b"garbage from an older run")
    assert list_slice(("2026-10-01", "2026-10-31"), tmp_path, _pages([[{"id": "W1"}]])) == 1
    with gzip.open(tmp_path / "2026-10-01.jsonl.gz", "rt") as handle:
        assert [json.loads(line)["id"] for line in handle] == ["W1"]


def test_queue_has_room():
    assert queue_has_room(queued=30_000, need=14_000, cap=50_000)
    assert not queue_has_room(queued=40_000, need=14_000, cap=50_000)
    assert queue_has_room(queued=0, need=80_000, cap=50_000)  # one oversized shard may go when the queue is empty
