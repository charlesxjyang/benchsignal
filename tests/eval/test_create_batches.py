"""Tests for throttled, resumable batch creation (fake client, no network)."""

import json

import pytest

from instrument_dataset.eval.run_batch import SubmitThrottled, create_batches


class FakeRateLimit(Exception):
    def __init__(self, retry_after="30"):
        super().__init__("429")
        self.response = type("R", (), {"headers": {"retry-after": retry_after}})()


class FakeBatches:
    def __init__(self, fail_on=(), error=None):
        self.created, self.fail_on, self.error = [], set(fail_on), error

    def create(self, requests):
        call = len(self.created) + len(getattr(self, "_failed", []))
        if call in self.fail_on:
            self.fail_on.discard(call)
            self._failed = getattr(self, "_failed", []) + [call]
            raise self.error
        self.created.append(requests)
        return type("B", (), {"id": f"msgbatch_{len(self.created)}"})()


class FakeClient:
    def __init__(self, batches):
        self.messages = type("M", (), {"batches": batches})()
        self.options = None

    def with_options(self, **options):
        self.options = options
        return self


def _run(tmp_path, client, chunks, sleeps):
    return create_batches(client, chunks, tmp_path / "c.batch.json", {"config": "c", "papers": 3}, "submit c",
                          projected_usd=3.0, ledger=tmp_path / "ledger.jsonl", sleep=sleeps.append,
                          rate_limit_error=FakeRateLimit)


def test_creates_each_chunk_once_with_retries_off_and_spacing(tmp_path):
    client, sleeps = FakeClient(FakeBatches()), []
    state = _run(tmp_path, client, [[1], [2], [3]], sleeps)
    assert state["batch_ids"] == ["msgbatch_1", "msgbatch_2", "msgbatch_3"] and state["complete"] is True
    assert client.options == {"max_retries": 0}  # the SDK must never silently re-send a paid create
    assert len(sleeps) == 2  # spacing between creates, not before the first
    ledger = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 1 and ledger[0]["run_id"] == "msgbatch_1" and ledger[0]["projected_usd"] == 3.0


def test_rate_limit_saves_progress_and_resume_creates_only_the_rest(tmp_path):
    batches = FakeBatches(fail_on={1}, error=FakeRateLimit("45"))
    client, sleeps = FakeClient(batches), []
    with pytest.raises(SubmitThrottled) as throttled:
        _run(tmp_path, client, [[1], [2], [3]], sleeps)
    assert throttled.value.retry_after == 45
    saved = json.loads((tmp_path / "c.batch.json").read_text())
    assert saved["batch_ids"] == ["msgbatch_1"] and saved["complete"] is False and "pending_create" not in saved
    state = _run(tmp_path, client, [[1], [2], [3]], sleeps)
    assert state["complete"] is True and batches.created == [[1], [2], [3]]  # chunk 1 was not created twice
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 1


def test_ambiguous_failure_blocks_resume_until_reconciled(tmp_path):
    client, sleeps = FakeClient(FakeBatches(fail_on={1}, error=TimeoutError("read timed out"))), []
    with pytest.raises(TimeoutError):
        _run(tmp_path, client, [[1], [2]], sleeps)
    saved = json.loads((tmp_path / "c.batch.json").read_text())
    assert saved["pending_create"]["chunk"] == 1  # the batch may exist: never create it again automatically
    with pytest.raises(SystemExit, match="reconcile"):
        _run(tmp_path, client, [[1], [2]], sleeps)


def test_resume_refuses_if_chunking_changed(tmp_path):
    client, sleeps = FakeClient(FakeBatches(fail_on={1}, error=FakeRateLimit())), []
    with pytest.raises(SubmitThrottled):
        _run(tmp_path, client, [[1], [2]], sleeps)
    with pytest.raises(SystemExit, match="chunk"):
        _run(tmp_path, client, [[1, 2], [3]], sleeps)
