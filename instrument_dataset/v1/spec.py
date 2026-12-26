"""The v1 extraction contract: output JSON schema, system prompt, and how a paper is presented to the model.

Lessons from an earlier version built into this:
- No worked examples with quotable sentences (the earlier prompt's were copied verbatim into ~8% of outputs).
- An empty result is explicitly correct, so the model has no reason to invent something.
- Vendor and model are captured *as written*; unstated vendors are null, never inferred or "Unknown".
- Each mention says what kind of thing it is and whether this paper actually used it, so software,
  kits and instruments cited from other work can be excluded downstream instead of polluting counts.
- Evidence must be verbatim, so every mention can be checked against the source (see verify.py).
"""

from __future__ import annotations

import hashlib
import json
from typing import List, Optional, Sequence, Tuple

ENTITY_KINDS = ["instrument", "instrument_accessory", "facility_or_service", "software", "consumable_or_kit"]
USAGE_ROLES = ["used_in_this_work", "referenced_from_other_work", "subject_of_study", "simulated_or_designed"]
LOCATIONS = ["methods", "other_main_text", "caption_or_table", "supplementary"]
DOCUMENT_TYPES = ["original_research", "review", "methods_or_protocol", "case_report", "other"]
MENTION_FIELDS = ["entity_kind", "usage_role", "instrument_type", "technique", "vendor_as_written", "model_as_written",
                  "facility_as_written", "vendor_location_as_written", "evidence", "location_in_paper"]
SUPPLEMENT_HEADER = "=== SUPPLEMENTARY FILE: {name} ==="
TRUNCATION_MARK = "\n[TRUNCATED]"


def _nullable(description: str) -> dict:
    return {"anyOf": [{"type": "string"}, {"type": "null"}], "description": description}


_MENTION = {
    "type": "object",
    "properties": {
        "entity_kind": {"type": "string", "enum": ENTITY_KINDS},
        "usage_role": {"type": "string", "enum": USAGE_ROLES},
        "instrument_type": {"type": "string", "description": "Generic English class name, singular, lowercase, no vendor or model."},
        "technique": _nullable("Measurement technique or mode as named in the paper."),
        "vendor_as_written": _nullable("Manufacturer exactly as written; null if not named."),
        "model_as_written": _nullable("Model, series or product name exactly as written; null if not named."),
        "facility_as_written": _nullable("Named facility, core, beamline or service provider where it was used."),
        "vendor_location_as_written": _nullable("Location given next to the vendor, e.g. city and country."),
        "evidence": {"type": "string", "description": "Verbatim passage from the text, at most about 300 characters."},
        "location_in_paper": {"type": "string", "enum": LOCATIONS},
    },
    "required": MENTION_FIELDS,
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "document_type": {"type": "string", "enum": DOCUMENT_TYPES},
        "mentions": {"type": "array", "items": _MENTION},
    },
    "required": ["document_type", "mentions"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You extract scientific instruments from research papers for a public dataset of instrument usage.

You receive the text of one paper, extracted from its PDF. Supplementary files may follow, each starting with a line "=== SUPPLEMENTARY FILE: <name> ===". Return JSON that matches the schema.

What to list, one entry per distinct item:
- instrument: physical apparatus used to measure, image, analyse, prepare or process samples or subjects, such as spectrometers, microscopes, chromatographs, diffractometers, sequencers, cytometers, plate readers, imaging scanners, mills, furnaces, reactors, centrifuges, cryostats, lasers, telescopes or clinical imaging systems. List an instrument even when the paper only says a measurement was made with a technique; then instrument_type is the implied instrument, and vendor and model are null.
- instrument_accessory: a component or add-on that has its own maker or model, such as a detector, camera, probe, stage, holder or source.
- facility_or_service: a named core facility, beamline, or outside lab or company that made measurements for the authors.
- software: named software that the authors used.
- consumable_or_kit: named kits, columns, cartridges, chips or reagent products that carry a brand or product name. Do not list ordinary chemicals.

Do not list: items that appear only in the reference list; unnamed general lab ware with no analytical role (pipettes, glassware, stirrers); statistical methods; organisms, cell lines or samples.

usage_role:
- used_in_this_work: the authors used it to produce this paper's results, including in supplementary files.
- referenced_from_other_work: it is mentioned as used by others or in earlier studies, as is common in introductions and reviews.
- subject_of_study: the paper develops, builds, characterises or evaluates the item itself.
- simulated_or_designed: a modelled, simulated or proposed item that was not physically used.

Fields:
- instrument_type: a short generic English name for the class of item, singular and lowercase, without vendor or model.
- technique: the technique or mode as the paper names it, otherwise null.
- vendor_as_written: the manufacturer exactly as the paper writes it. Use null when the paper does not name one. Never infer a manufacturer from a model name or from your own knowledge, and never write "Unknown". A city or country goes in vendor_location_as_written instead.
- model_as_written: the model, series or product name exactly as written, otherwise null.
- facility_as_written: the named facility, core, beamline or service provider where it was used, otherwise null.
- vendor_location_as_written: the location given next to the vendor, otherwise null.
- evidence: one passage copied character for character from the text, at most about 300 characters, that names the item or the measurement. Do not paraphrase, translate, correct typos or join separate passages.
- location_in_paper: methods (methods or experimental sections), other_main_text, caption_or_table, or supplementary.

Rules:
1. One entry per distinct physical item. If the same instrument is mentioned several times, list it once and use the most informative passage, the one that names its vendor or model. Two different instruments of the same type are two entries.
2. If one sentence names several instruments or techniques, make one entry for each; they may share the same evidence passage.
3. For papers in other languages, write instrument_type in English, and keep the *_as_written fields and the evidence in the original language.
4. If the paper contains nothing to list, as in purely theoretical or computational work, opinion pieces and many reviews, return "mentions": []. An empty list is a correct answer, not a failure.
5. document_type is original_research, review, methods_or_protocol, case_report or other."""

REFERENCE_ADDENDUM = """

This annotation is the reference that other systems will be scored against. Be exhaustive: read every methods subsection, every figure and table caption, and every supplementary file. Before answering, check each vendor, model and evidence string against the text."""

PROMPT_VERSION = hashlib.sha256((SYSTEM_PROMPT + json.dumps(SCHEMA, sort_keys=True)).encode()).hexdigest()[:12]


def build_paper_input(main_text: str, supplementary: Sequence[Tuple[str, str]], max_chars: int) -> Tuple[str, bool]:
    """Main text then each supplementary file under a header; cut at max_chars (main text is kept first)."""
    parts = [main_text.strip()]
    for name, text in supplementary:
        if text.strip():
            parts.append(SUPPLEMENT_HEADER.format(name=name) + "\n" + text.strip())
    full = "\n\n".join(parts)
    if len(full) <= max_chars:
        return full, False
    return full[:max_chars] + TRUNCATION_MARK, True


def parse_output(text: str) -> Optional[dict]:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("mentions"), list) else None
