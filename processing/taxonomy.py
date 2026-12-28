"""Mapped vendor and instrument class columns for BenchSignal mentions.

Lookup order for each mention:

    vendor:           owner rules that need the instrument (Philips, GE, PerkinElmer, ...)
                      -> vendor_mapping_dict.json (exact spelling, then same mechanical key)
                      -> curated rules in vendor_canonical.py -> cleaned original name
    instrument_class: instrument_mapping_dict.json (exact spelling, then same key)
                      -> curated synonyms in instrument_taxonomy.py -> original wording

The two JSON dicts at the repo root are the editable source of truth: change a value there and
run `python -m instrument_dataset.v1.names` to rewrite the published tables. Keys use
`processing.normalize_instruments.normalize_name` (lower case, punctuation removed), as before.

`Taxonomy.apply(row)` adds `vendor_id, vendor` right after `vendor_as_written` and
`instrument_class_id, instrument_class` right after `instrument_type`. Software rows get nulls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

from processing.instrument_taxonomy import _SYN_INDEX, instrument_class_key, slug
from processing.normalize_instruments import normalize_name
from processing.vendor_canonical import _ALIASES_RE, _LEGAL, _LOCATIONS, _contextual, vendor_key

REPO = Path(__file__).resolve().parents[1]
VENDOR_DICT = REPO / "vendor_mapping_dict.json"
INSTRUMENT_DICT = REPO / "instrument_mapping_dict.json"
SKIP_KINDS = {"software"}
MAPPED_COLUMNS = ("vendor_id", "vendor", "instrument_class_id", "instrument_class")


def fallback_vendor_display(raw: str) -> str:
    """The original name without parentheticals, address after a comma, legal suffix or trailing country."""
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", raw)
    if not s.strip().lower().startswith("becton"):
        s = s.split(",")[0]
    toks = s.split()
    while len(toks) > 1 and re.sub(r"[^a-z]", "", toks[-1].lower()) in (_LEGAL | _LOCATIONS):
        toks.pop()
    out = " ".join(toks).strip(" .;:-,")
    return out or raw.strip()


def fallback_class_display(raw: str) -> str:
    """The original wording, with spacing tidied and a capitalized first word lowered ("High shear mixer")."""
    s = " ".join(raw.split())
    if len(s) > 1 and s[0].isupper() and not any(c.isupper() for c in s[1:]):
        s = s[0].lower() + s[1:]
    return s


class VendorMapper:
    def __init__(self, mapping: Dict[str, str]):
        self.exact = {normalize_name(k): v for k, v in mapping.items() if v}
        self.by_key: Dict[str, str] = {}
        for k, v in sorted(self.exact.items()):
            self.by_key.setdefault(vendor_key(k), v)

    @classmethod
    def from_file(cls, path: Path = VENDOR_DICT) -> "VendorMapper":
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, raw: Optional[str], instrument_type: Optional[str] = None) -> Optional[str]:
        key = vendor_key(raw)
        if not key:
            return None
        ctx = _contextual(key, instrument_type or "")
        if ctx:
            return ctx
        hit = self.exact.get(normalize_name(raw)) or self.by_key.get(key)
        if hit:
            return hit
        for rx, name in _ALIASES_RE:
            if rx.match(key):
                return name
        return fallback_vendor_display(raw)


class InstrumentMapper:
    def __init__(self, mapping: Dict[str, str]):
        self.exact = {normalize_name(k): v for k, v in mapping.items() if v}
        self.by_key: Dict[str, str] = {}
        for k, v in sorted(self.exact.items()):
            self.by_key.setdefault(instrument_class_key(k), v)

    @classmethod
    def from_file(cls, path: Path = INSTRUMENT_DICT) -> "InstrumentMapper":
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, raw: Optional[str]) -> Optional[str]:
        if not isinstance(raw, str) or not raw.strip():
            return None
        hit = self.exact.get(normalize_name(raw))
        if hit:
            return hit
        key = instrument_class_key(raw)
        return self.by_key.get(key) or _SYN_INDEX.get(key) or fallback_class_display(raw)


class Taxonomy:
    def __init__(self, vendors: VendorMapper, classes: InstrumentMapper):
        self.vendors, self.classes = vendors, classes

    @classmethod
    def from_repo(cls) -> "Taxonomy":
        return cls(VendorMapper.from_file(), InstrumentMapper.from_file())

    def values(self, entity_kind: Optional[str], instrument_type: Optional[str],
               vendor_as_written: Optional[str]) -> Dict[str, Optional[str]]:
        if entity_kind in SKIP_KINDS:
            return dict.fromkeys(MAPPED_COLUMNS)
        vendor = self.vendors(vendor_as_written, instrument_type)
        cls_ = self.classes(instrument_type)
        return {"vendor_id": (slug(vendor) or None) if vendor else None, "vendor": vendor,  # no id for a name without Latin letters
                "instrument_class_id": (slug(cls_) or None) if cls_ else None, "instrument_class": cls_}

    def apply(self, row: dict) -> dict:
        """A copy of the mention row with the mapped columns placed after their originals."""
        mapped = self.values(row.get("entity_kind"), row.get("instrument_type"), row.get("vendor_as_written"))
        out = {}
        for k, v in row.items():
            if k in MAPPED_COLUMNS:
                continue
            out[k] = v
            if k == "instrument_type":
                out["instrument_class_id"], out["instrument_class"] = mapped["instrument_class_id"], mapped["instrument_class"]
            elif k == "vendor_as_written":
                out["vendor_id"], out["vendor"] = mapped["vendor_id"], mapped["vendor"]
        for k in MAPPED_COLUMNS:  # rows without the original column still get the mapped one
            out.setdefault(k, mapped[k])
        return out
