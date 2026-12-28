"""Extend the vendor and instrument name dictionaries with spellings seen in the dataset.

The mapping is `processing.taxonomy.Taxonomy`, driven by the two JSON dictionaries at the repo root:

    vendor_as_written  ->  vendor_id, vendor                       (company selling it in 2026)
    instrument_type    ->  instrument_class_id, instrument_class   (canonical instrument class)

1. --migrate-original: one-time conversion of the original dicts to the v1 naming
   (readable names, operating company instead of Danaher/Waters, dropped non-vendor entries).
2. --expand: adds every spelling seen at least --min-mentions times to the dicts. Existing entries
   are never changed, so hand edits in the JSON stick.

    python scripts/build_taxonomy.py --data <local copy of the dataset> --expand

Then run `python -m instrument_dataset.v1.names` to write the names into the dataset's tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing.instrument_taxonomy import _SYN_INDEX, instrument_class_key  # noqa: E402
from processing.normalize_instruments import normalize_name  # noqa: E402
from processing.taxonomy import (  # noqa: E402
    INSTRUMENT_DICT, VENDOR_DICT, InstrumentMapper, VendorMapper, fallback_class_display, fallback_vendor_display,
)
from processing.vendor_canonical import _ALIASES_RE, _contextual, vendor_key  # noqa: E402

# --- one-time migration of the original (v0) dicts -------------------------------------------------
VENDOR_OVERRIDES = {  # original entry -> v1 value (None drops it)
    "ab sciex": "SCIEX", "molecular devices": "Molecular Devices", "beckman coulter inc": "Beckman Coulter",
    "ta instruments": "TA Instruments", "philips": "Philips", "phillips analytical": "Malvern Panalytical",
    "aaptec": "AAPPTec", "aapptec": "AAPPTec", "netherlands": None,
}
INSTRUMENT_OVERRIDES = {"waters corporation": None, "elisa kit": "ELISA kit", "elisa reader": "plate reader"}
INSTRUMENT_RENAMES = {
    "Fluorescence Spectrometer": "fluorescence spectrometer", "nmr spectrometer": "NMR spectrometer",
    "ftir spectrometer": "FTIR spectrometer", "gcms": "GC-MS", "hplc": "HPLC", "icpms": "ICP-MS",
    "realtime pcr": "real-time PCR system", "uvvis spectrometer": "UV-Vis spectrophotometer",
    "xray diffraction": "X-ray diffractometer", "squid magnetometer": "SQUID magnetometer",
}


def _vendor_source(raw: str, itype, vm: VendorMapper) -> str:
    key = vendor_key(raw)
    if _contextual(key, itype or ""):
        return "context"
    if vm.exact.get(normalize_name(raw)) or vm.by_key.get(key):
        return "dict"
    if any(rx.match(key) for rx, _ in _ALIASES_RE):
        return "rule"
    return "fallback"


def _class_source(raw: str, im: InstrumentMapper) -> str:
    if im.exact.get(normalize_name(raw)) or im.by_key.get(instrument_class_key(raw)):
        return "dict"
    return "rule" if instrument_class_key(raw) in _SYN_INDEX else "fallback"


def migrate_original(vendor_counts: pd.DataFrame) -> tuple[dict, dict]:
    """Convert the original dicts' values to v1 names; display names for unaliased vendors come from the data."""
    orig_v = json.loads(VENDOR_DICT.read_text())
    orig_i = json.loads(INSTRUMENT_DICT.read_text())
    top = (vendor_counts.assign(vkey=vendor_counts.raw.map(vendor_key)).sort_values("n", ascending=False)
           .drop_duplicates("vkey").set_index("vkey").raw)
    rules = VendorMapper({})
    v = {}
    for k, val in orig_v.items():
        k = normalize_name(k)
        if k in VENDOR_OVERRIDES:
            if VENDOR_OVERRIDES[k]:
                v[k] = VENDOR_OVERRIDES[k]
            continue
        if _vendor_source(val, None, rules) == "fallback":
            v[k] = fallback_vendor_display(top[vendor_key(val)]) if vendor_key(val) in top.index else val.title()
        else:
            v[k] = rules(val)
    i = {}
    for k, val in orig_i.items():
        k = normalize_name(k)
        if k in INSTRUMENT_OVERRIDES:
            if INSTRUMENT_OVERRIDES[k]:
                i[k] = INSTRUMENT_OVERRIDES[k]
            continue
        i[k] = INSTRUMENT_RENAMES.get(val, val)
    return v, i


def load_counts(data: Path) -> pd.DataFrame:
    con = duckdb.connect()
    return con.sql(f"""
        select entity_kind = 'software' as is_software, vendor_as_written, instrument_type, count(*) n
        from read_parquet('{data}/data/*/*/mentions.parquet', union_by_name=true) group by all""").df()


def expand(vdict: dict, idict: dict, counts: pd.DataFrame, min_mentions: int) -> tuple[dict, dict, dict]:
    """Add every spelling seen >= min_mentions times; unaliased groups take their most common spelling."""
    pub = counts[~counts.is_software]
    vm, im = VendorMapper(vdict), InstrumentMapper(idict)
    added = {"vendor": 0, "instrument": 0}

    vc = pub.dropna(subset=["vendor_as_written"]).groupby("vendor_as_written", as_index=False).n.sum()
    vc["vkey"] = vc.vendor_as_written.map(vendor_key)
    vc = vc[vc.vkey != ""]
    group_top = vc.sort_values("n", ascending=False).drop_duplicates("vkey").set_index("vkey").vendor_as_written
    new_v = dict(vdict)
    # every spelling seen often enough, plus the most common spelling of every group that is, so all
    # spellings of a vendor resolve to one name through the dict's mechanical-key index
    gtot = vc.groupby("vkey").n.sum()
    reps = vc[vc.vkey.isin(gtot[gtot >= min_mentions].index) & vc.vendor_as_written.isin(group_top.values)]
    pick = pd.concat([vc[vc.n >= min_mentions], reps]).drop_duplicates("vendor_as_written")
    for raw, n, vkey in pick[["vendor_as_written", "n", "vkey"]].itertuples(index=False):
        k = normalize_name(raw)
        if not k or k in new_v:
            continue
        src = _vendor_source(raw, None, vm)
        new_v[k] = fallback_vendor_display(group_top[vkey]) if src == "fallback" else vm(raw, None)
        added["vendor"] += 1

    tc = pub.dropna(subset=["instrument_type"]).groupby("instrument_type", as_index=False).n.sum()
    tc["ikey"] = tc.instrument_type.map(instrument_class_key)
    tc = tc[tc.ikey != ""]
    tgroup_top = tc.sort_values("n", ascending=False).drop_duplicates("ikey").set_index("ikey").instrument_type
    new_i = dict(idict)
    tgtot = tc.groupby("ikey").n.sum()
    treps = tc[tc.ikey.isin(tgtot[tgtot >= min_mentions].index) & tc.instrument_type.isin(tgroup_top.values)]
    tpick = pd.concat([tc[tc.n >= min_mentions], treps]).drop_duplicates("instrument_type")
    for raw, n, ikey in tpick[["instrument_type", "n", "ikey"]].itertuples(index=False):
        k = normalize_name(raw)
        if not k or k in new_i:
            continue
        src = _class_source(raw, im)
        new_i[k] = fallback_class_display(tgroup_top[ikey]) if src == "fallback" else im(raw)
        added["instrument"] += 1
    return dict(sorted(new_v.items())), dict(sorted(new_i.items())), added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="local copy of the dataset")
    ap.add_argument("--migrate-original", action="store_true", help="one-time: convert the original dicts first")
    ap.add_argument("--expand", action="store_true", help="add spellings seen in the data to the dicts")
    ap.add_argument("--min-mentions", type=int, default=3)
    a = ap.parse_args()

    counts = load_counts(a.data)
    if a.migrate_original:
        vc = counts[~counts.is_software].dropna(subset=["vendor_as_written"]).groupby("vendor_as_written", as_index=False).n.sum()
        v, i = migrate_original(vc.rename(columns={"vendor_as_written": "raw"}))
        VENDOR_DICT.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")
        INSTRUMENT_DICT.write_text(json.dumps(i, indent=2, ensure_ascii=False) + "\n")
        print(f"migrated original dicts: {len(v)} vendor, {len(i)} instrument entries")
    if a.expand:
        v, i, added = expand(json.loads(VENDOR_DICT.read_text()), json.loads(INSTRUMENT_DICT.read_text()),
                             counts, a.min_mentions)
        VENDOR_DICT.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")
        INSTRUMENT_DICT.write_text(json.dumps(i, indent=2, ensure_ascii=False) + "\n")
        print(f"expanded dicts: +{added['vendor']} vendor, +{added['instrument']} instrument entries "
              f"(now {len(v)} and {len(i)})")


if __name__ == "__main__":
    main()
