"""Tests for the 2026 production driver's pure parts: sharding, state, and what to do next."""

import gzip
import json

from instrument_dataset.v1.run2026 import N_SHARDS, month_slices, next_actions, shard_of, write_shards


def test_shard_of_is_stable_and_in_range():
    assert shard_of("https://openalex.org/W4400000123") == 4400000123 % N_SHARDS
    assert shard_of("W17") == 17 % N_SHARDS
    assert all(0 <= shard_of(f"W{i}") < N_SHARDS for i in range(1000))


def test_write_shards_groups_works_by_id_bucket(tmp_path):
    works = [{"id": f"https://openalex.org/W{i}", "title": str(i)} for i in range(10)]
    counts = write_shards(iter(works), tmp_path, n_shards=3)
    assert counts == {0: 4, 1: 3, 2: 3}
    with gzip.open(tmp_path / "0001.works.jsonl.gz", "rt") as handle:
        assert [json.loads(line)["title"] for line in handle] == ["1", "4", "7"]


def test_month_slices_cover_the_year_without_gaps():
    slices = month_slices(2026)
    assert slices[0] == ("2026-01-01", "2026-01-31") and slices[1] == ("2026-02-01", "2026-02-28")
    assert slices[-1] == ("2026-12-01", "2026-12-31") and len(slices) == 12


def test_next_actions_finalizes_ended_batches_and_limits_shards_in_flight():
    states = {0: {"stage": "done"}, 1: {"stage": "submitted"}, 2: {"stage": "submitted"}, 3: {"stage": "new"}, 4: {"stage": "acquired"}}
    finalize, acquire = next_actions(states, ended={1}, max_in_flight=2)
    assert finalize == [1] and acquire == 4  # an already-acquired shard goes first; 2 stays in flight
    finalize, acquire = next_actions({1: {"stage": "submitted"}, 2: {"stage": "submitted"}, 3: {"stage": "new"}}, ended=set(), max_in_flight=2)
    assert finalize == [] and acquire is None  # both slots busy
    assert next_actions({0: {"stage": "done"}}, ended=set(), max_in_flight=2) == ([], None)


def test_next_actions_never_acquires_past_last_shard():
    states = {9: {"stage": "submitted"}, 10: {"stage": "acquiring"}, 11: {"stage": "new"}}
    assert next_actions(states, ended=set(), max_in_flight=3, last_shard=10) == ([], 10)
    states[10] = {"stage": "submitted"}
    assert next_actions(states, ended={9}, max_in_flight=3, last_shard=10) == ([9], None)


def test_in_scope_drops_excluded_openalex_fields():
    from instrument_dataset.v1.run2026 import SCOPE, in_scope
    nursing = {"primary_topic": {"field": {"id": "https://openalex.org/fields/29"}}}
    medicine = {"primary_topic": {"field": {"id": "https://openalex.org/fields/27"}}}
    assert not in_scope(nursing) and in_scope(medicine) and in_scope({"primary_topic": None})
    assert "primary_topic.field.id:!fields/29" in SCOPE and "primary_topic.field.id:!fields/36" in SCOPE
    assert not in_scope({"primary_topic": {"field": {"id": "https://openalex.org/fields/36"}}})


def test_month_committed_uses_actual_when_collected_else_projection(tmp_path):
    import json as _json
    from instrument_dataset.v1.run2026 import month_committed_usd, projected_usd_per_paper, within_monthly_cap
    ledger = tmp_path / "l.jsonl"
    rows = [
        {"at": "2026-10-30T00:00:00+00:00", "run_id": "old", "what": "submit x", "projected_usd": 40.0, "actual_usd": None},
        {"at": "2026-11-24T00:00:00+00:00", "run_id": "a", "what": "submit c (10000 papers, data/run2026/work/0000/manifest.csv)", "projected_usd": 30.0, "actual_usd": None},
        {"at": "2026-11-24T01:00:00+00:00", "run_id": "a", "what": "collect c", "projected_usd": None, "actual_usd": 20.0},
        {"at": "2026-11-24T02:00:00+00:00", "run_id": "b", "what": "submit c (12000 papers, data/run2026/work/0001/manifest.csv)", "projected_usd": 36.0, "actual_usd": None},
    ]
    ledger.write_text("".join(_json.dumps(r) + "\n" for r in rows))
    assert month_committed_usd(ledger, "2026-11") == 56.0  # 20 collected + 36 in flight; October not counted
    assert projected_usd_per_paper(ledger) == 0.003
    assert within_monthly_cap(456.0, 44.0, 500.0) and not within_monthly_cap(456.0, 44.5, 500.0)


def test_run_year_comes_from_environment():
    import subprocess, sys
    code = "import instrument_dataset.v1.run2026 as r; print(r.YEAR, r.DATA, r.STATE.name)"
    default = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             env={**__import__("os").environ, "PIPELINE_RUN_YEAR": "2026"}).stdout.split()
    assert default == ["2026", "data/run2026", "run2026_state"]
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PIPELINE_RUN_YEAR": "2025"}).stdout.split()
    assert other == ["2025", "data/run2025", "run2025_state"]


def test_projected_rate_uses_runs_of_any_year(tmp_path):
    import json
    from instrument_dataset.v1.run2026 import projected_usd_per_paper
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {"at": "2026-12-01T00:00:00+00:00", "run_id": "a", "what": "submit c (10000 papers, data/run2026/work/0000/manifest.csv)", "projected_usd": 25.0, "actual_usd": None},
        {"at": "2027-01-01T00:00:00+00:00", "run_id": "b", "what": "submit c (10000 papers, data/run2025/work/0000/manifest.csv)", "projected_usd": 30.0, "actual_usd": None},
        {"at": "2027-01-01T00:00:00+00:00", "run_id": "c", "what": "submit c (100 papers, data/pilot2026/manifest.csv)", "projected_usd": 99.0, "actual_usd": None},
    ]
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert projected_usd_per_paper(ledger) == 0.003


def test_shards_without_a_config_are_haiku():
    from instrument_dataset.v1.run2026 import shard_config

    assert shard_config({"stage": "submitted"}) == "haiku_med_full"
    assert shard_config({"stage": "submitted", "config": "luna_med_full"}) == "luna_med_full"


def test_standard_workers_track_a_background_collect(monkeypatch):
    import threading

    from instrument_dataset.v1 import run2026

    gate, calls = threading.Event(), []

    def fake_collect(configs, runs):
        calls.append((configs, runs))
        gate.wait(5)

    workers = run2026.StandardWorkers(collect=fake_collect)
    workers.ensure(70, "luna_med_std")
    workers.ensure(70, "luna_med_std")  # already running: no second thread
    assert workers.busy() and not workers.ended(70)
    gate.set()
    workers.threads[70].join(5)
    assert workers.ended(70) and not workers.busy() and len(calls) == 1


def test_standard_worker_errors_are_retried(monkeypatch):
    from instrument_dataset.v1 import run2026

    attempts = []

    def flaky(configs, runs):
        attempts.append(1)
        if len(attempts) == 1:
            raise SystemExit("network")

    workers = run2026.StandardWorkers(collect=flaky)
    workers.ensure(71, "luna_med_std")
    workers.threads[71].join(5)
    assert not workers.ended(71) and "network" in workers.errors[71]
    workers.ensure(71, "luna_med_std")
    workers.threads[71].join(5)
    assert workers.ended(71) and len(attempts) == 2


def test_topup_lists_only_new_works_into_new_shards(tmp_path, monkeypatch):
    import gzip
    import json

    from instrument_dataset.v1 import run2026

    write_shards(iter([{"id": f"https://openalex.org/W{i}"} for i in range(6)]), tmp_path, n_shards=2)

    def fake_pages(start, end, cursor="*"):
        if start.endswith("-01-01"):
            yield [{"id": f"https://openalex.org/W{i}"} for i in range(3, 10)], None

    monkeypatch.setattr(run2026, "TOPUP_WORKS_PER_SHARD", 3)
    counts = run2026.topup_corpus(tmp_path, pages=fake_pages)
    assert sorted(counts) == [2, 3] and sum(counts.values()) == 4  # W6-W9 are new; W3-W5 were already listed
    assert run2026.shard_numbers(tmp_path) == [0, 1, 2, 3]
    ids = {json.loads(line)["id"] for n in (2, 3) for line in gzip.open(tmp_path / f"{n:04d}.works.jsonl.gz", "rt")}
    assert ids == {f"https://openalex.org/W{i}" for i in range(6, 10)}
    assert json.loads((tmp_path / "_topup1.json").read_text())["new_works"] == 4
    assert run2026.topup_corpus(tmp_path) == {}  # idempotent


def test_topup_stops_at_last_date(tmp_path, monkeypatch):
    from instrument_dataset.v1 import run2026

    write_shards(iter([{"id": "https://openalex.org/W1"}]), tmp_path, n_shards=1)
    asked = []

    def fake_pages(start, end, cursor="*"):
        asked.append((start, end))
        return iter(())

    monkeypatch.setattr(run2026, "TOPUP_LAST_DATE", "2026-11-30")
    run2026.topup_corpus(tmp_path, pages=fake_pages)
    assert max(asked) == ("2026-11-01", "2026-11-30") and len(asked) == 11


def test_relist_topup_rebuilds_lost_shards_incrementally_and_resumes(tmp_path, monkeypatch):
    import gzip
    import json

    from instrument_dataset.v1 import run2026

    def fake_pages(start, end, cursor="*"):
        if start.endswith("-01-01"):
            yield [{"id": f"https://openalex.org/W{i}"} for i in range(0, 6)], None
        if start.endswith("-02-01"):
            yield [{"id": f"https://openalex.org/W{i}"} for i in range(5, 12)], None  # W5 listed twice

    known = {f"https://openalex.org/W{i}" for i in (0, 1, 7)}  # already in finished shards
    counts = run2026.relist_topup(tmp_path, known, first=5, per_shard=3, pages=fake_pages)
    assert counts == {5: 3, 6: 3, 7: 3}  # W2-W6, W8-W11: 9 new works

    def ids(n):
        return [json.loads(line)["id"] for line in gzip.open(tmp_path / f"{n:04d}.works.jsonl.gz", "rt")]

    assert ids(5) == [f"https://openalex.org/W{i}" for i in (2, 3, 4)]

    assert len(set(sum((ids(n) for n in (5, 6, 7)), []))) == 9
    assert not (tmp_path / run2026.RELISTING).exists()
    assert json.loads((tmp_path / "_topup1.json").read_text())["shards"] == [5, 6, 7]
    assert run2026.relist_topup(tmp_path, known, first=5, pages=fake_pages) == {}  # idempotent


def test_relist_topup_resume_skips_works_in_written_shards(tmp_path):
    import gzip
    import json

    from instrument_dataset.v1 import run2026

    run2026._write_shard_file(tmp_path, 5, [{"id": "https://openalex.org/W2"}, {"id": "https://openalex.org/W3"}])

    def fake_pages(start, end, cursor="*"):
        if start.endswith("-01-01"):
            yield [{"id": f"https://openalex.org/W{i}"} for i in range(2, 6)], None

    counts = run2026.relist_topup(tmp_path, set(), first=5, per_shard=10, pages=fake_pages)
    assert counts == {6: 2}
    assert [json.loads(l)["id"] for l in gzip.open(tmp_path / "0006.works.jsonl.gz", "rt")] == ["https://openalex.org/W4", "https://openalex.org/W5"]


def test_shard_numbers_include_shards_known_only_from_state(tmp_path):
    from instrument_dataset.v1 import run2026

    shards, states = tmp_path / "shards", tmp_path / "state"
    shards.mkdir(), states.mkdir()
    (states / "0098.json").write_text("{}")
    run2026._write_shard_file(shards, 99, [{"id": "https://openalex.org/W1"}])
    assert run2026.shard_numbers(shards) == [99]
    assert run2026.shard_numbers(shards, states) == [98, 99]


def test_month_slices_can_cover_one_month():
    assert month_slices(2025, [12]) == [("2025-12-01", "2025-12-31")]


def test_run_months_and_shards_come_from_the_environment():
    import subprocess
    import sys

    code = "from instrument_dataset.v1 import run2026 as r; print(r.YEAR, r.N_SHARDS, r.RUN_MONTHS, r.DATA)"
    env = {**__import__("os").environ, "PIPELINE_RUN_YEAR": "2025", "PIPELINE_RUN_MONTHS": "12", "PIPELINE_RUN_SHARDS": "13"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ["2025", "13", "[12]", "data/run2025"]
