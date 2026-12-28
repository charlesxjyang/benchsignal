import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from instrument_dataset.v1.release import CARD, key_like, operations, stage

FAKE_KEY = "AIza" + "x" * 35  # built here so that no key-shaped text is in the file


def _write(root, year, shard, works, evidence="a balance"):
    for top, name in [("raw", "works"), ("data", "papers"), ("data", "mentions")]:
        d = root / top / str(year) / f"shard={shard:04d}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"work_id": works, "evidence": [evidence] * len(works), "tags": [["x"]] * len(works)}), d / f"{name}.parquet")


def test_stage_leaves_out_works_released_under_another_year(tmp_path):
    _write(tmp_path / "hf", 2026, 0, ["a", "b"])
    _write(tmp_path / "run", 2025, 0, ["b", "c"])
    counts = stage(tmp_path / "run", tmp_path / "hf", tmp_path / "out", 2025)
    assert counts == {("raw", "works"): (1, 1), ("data", "papers"): (1, 1), ("data", "mentions"): (1, 1)}
    out = pq.read_table(tmp_path / "out/data/2025/shard=0000/papers.parquet", partitioning=None)
    assert out["work_id"].to_pylist() == ["c"]
    assert out.schema == pq.read_schema(tmp_path / "run/data/2025/shard=0000/papers.parquet")


def test_stage_stops_at_anything_shaped_like_a_key(tmp_path):
    _write(tmp_path / "hf", 2026, 0, ["a"])
    _write(tmp_path / "run", 2025, 0, ["c"], evidence=f"key={FAKE_KEY}")
    with pytest.raises(SystemExit) as stop:
        stage(tmp_path / "run", tmp_path / "hf", tmp_path / "out", 2025)
    assert "evidence" in str(stop.value) and FAKE_KEY not in str(stop.value)
    assert key_like(pa.table({"t": [[FAKE_KEY]], "u": ["ok"]})) == ["t"]  # also inside lists


def test_upload_sends_only_the_card_and_the_staged_tables(tmp_path):
    _write(tmp_path / "hf", 2026, 0, ["a"])
    _write(tmp_path / "run", 2025, 3, ["c"])
    stage(tmp_path / "run", tmp_path / "hf", tmp_path / "out", 2025)
    (tmp_path / "out/notes.txt").write_text("private")
    (tmp_path / "out/taxonomy").mkdir()
    pq.write_table(pa.table({"vendor_id": ["x"]}), tmp_path / "out/taxonomy/vendors.parquet")
    paths = [o.path_in_repo for o in operations(tmp_path / "out", CARD)]
    assert paths == ["README.md", "data/2025/shard=0003/mentions.parquet", "data/2025/shard=0003/papers.parquet", "raw/2025/shard=0003/works.parquet",
                     "taxonomy/vendors.parquet"]
