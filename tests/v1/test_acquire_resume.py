"""acquire_works resumes past a result file that a kill cut off mid-write."""

import json

from instrument_dataset.v1 import pilot


def test_truncated_saved_result_is_reacquired(tmp_path, monkeypatch):
    work = {"id": "https://openalex.org/W1", "doi": None, "title": "t", "publication_year": 2026, "type": "article",
            "language": "en", "primary_topic": None, "locations": [], "ids": {}}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "W1.json").write_text("")  # what a kill mid-write leaves behind
    calls = []
    monkeypatch.setattr(pilot, "acquire", lambda s3, fetcher, w: calls.append(w["id"]) or (None, [{"source": "pmc", "ok": False}]))
    pilot.acquire_works([work], tmp_path, workers=1, s3=None, fetcher=None)
    assert calls == ["https://openalex.org/W1"]
    saved = json.loads((tmp_path / "results" / "W1.json").read_text())
    assert saved["row"] is None and not list((tmp_path / "results").glob("*.tmp"))
