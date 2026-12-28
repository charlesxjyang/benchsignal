import pyarrow as pa
import pyarrow.parquet as pq

from instrument_dataset.v1.names import add_names, build
from processing.taxonomy import MAPPED_COLUMNS, Taxonomy

ROWS = [  # entity_kind, instrument_type, vendor_as_written
    ("instrument", "transmission electron microscope", "FEI"),
    ("software", "statistics package", "GraphPad"),
    ("instrument", "transmission electron microscope", None),
    ("instrument", "nmr spectrometer", "Bruker BioSpin"),
    ("consumable_or_kit", None, "Applied Biosystems"),
]


def _table(rows=ROWS):
    return pa.table({"work_id": [f"W{i}" for i in range(len(rows))], "entity_kind": [r[0] for r in rows],
                     "instrument_type": pa.array([r[1] for r in rows], pa.string()), "technique": pa.array([None] * len(rows), pa.string()),
                     "vendor_as_written": pa.array([r[2] for r in rows], pa.string()), "merged_mention_indexes": [[i] for i in range(len(rows))]})


def test_add_names_matches_the_row_mapping_and_changes_nothing_else():
    table, tax = _table(), Taxonomy.from_repo()
    named = add_names(table, {}, tax)
    assert named.to_pylist() == [tax.apply(r) for r in table.to_pylist()]
    assert named.column_names == list(tax.apply(table.to_pylist()[0]))
    assert named.drop_columns(list(MAPPED_COLUMNS)).equals(table)
    assert add_names(named, {}, tax).equals(named)  # safe to repeat


def test_build_names_every_year_and_counts_all_spellings(tmp_path):
    for year, shard, rows in [(2026, 0, ROWS), (2025, 0, [("instrument", "TEM", "FEI Company")])]:
        d = tmp_path / "hf/data" / str(year) / f"shard={shard:04d}"
        d.mkdir(parents=True)
        pq.write_table(_table(rows), d / "mentions.parquet")
    counts = build(tmp_path / "hf", tmp_path / "out", workers=1)
    assert counts["mentions"] == 6 and counts["shards"] == 2
    vendors = {r["vendor_id"]: r for r in pq.read_table(tmp_path / "out/taxonomy/vendors.parquet").to_pylist()}
    assert vendors["thermo-fisher-scientific"]["n_mentions"] == 3
    assert set(vendors["thermo-fisher-scientific"]["aliases"]) == {"FEI", "FEI Company", "Applied Biosystems"}
    assert "graphpad" not in vendors  # software has no standard names
    classes = {r["instrument_class_id"]: r for r in pq.read_table(tmp_path / "out/taxonomy/instrument_classes.parquet").to_pylist()}
    assert classes["nmr-spectrometer"]["synonyms"] == ["nmr spectrometer"]
    out = pq.read_table(tmp_path / "out/data/2025/shard=0000/mentions.parquet", partitioning=None)
    assert out["vendor"].to_pylist() == ["Thermo Fisher Scientific"]
