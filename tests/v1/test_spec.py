"""Tests for the v1 extraction spec: schema shape, prompt hygiene, paper input assembly, evidence verification."""

import json

from instrument_dataset.v1.spec import (
    MENTION_FIELDS, PROMPT_VERSION, SCHEMA, SYSTEM_PROMPT, build_paper_input, parse_output,
)
from instrument_dataset.v1.verify import locate_evidence


def _walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def test_every_object_in_schema_is_closed_and_fully_required():
    for node in _walk(SCHEMA):
        if isinstance(node, dict) and node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def test_schema_has_no_constraints_structured_outputs_rejects():
    banned = {"minLength", "maxLength", "minimum", "maximum", "multipleOf", "minItems", "maxItems"}
    assert not any(isinstance(n, dict) and banned & set(n) for n in _walk(SCHEMA))


def test_prompt_contains_no_copyable_example_evidence():
    # An earlier version copied its few-shot evidence verbatim; this prompt must not contain quotable example sentences.
    lowered = SYSTEM_PROMPT.lower()
    for phrase in ("characterized by 1h-nmr", "hplc (uv)", "mass spectroscopy", "shimadzu", "thermo fisher", "jq-1"):
        assert phrase not in lowered
    assert "[]" in SYSTEM_PROMPT  # empty output is explicitly allowed


def test_prompt_version_is_stable_hash():
    assert len(PROMPT_VERSION) == 12 and PROMPT_VERSION == PROMPT_VERSION.lower()


def test_build_paper_input_marks_supplementary_files_and_truncates():
    text, truncated = build_paper_input("MAIN " * 10, [("s1.pdf", "SI text")], max_chars=10_000)
    assert "=== SUPPLEMENTARY FILE: s1.pdf ===" in text and not truncated
    text, truncated = build_paper_input("x" * 500, [("s1.pdf", "y" * 500)], max_chars=600)
    assert truncated and len(text) <= 700 and text.startswith("x")


def test_parse_output_reads_structured_json():
    raw = json.dumps({"document_type": "original_research", "mentions": [{f: None for f in MENTION_FIELDS} | {
        "entity_kind": "instrument", "usage_role": "used_in_this_work", "instrument_type": "x-ray diffractometer",
        "evidence": "XRD was recorded on a SmartLab", "location_in_paper": "methods"}]})
    parsed = parse_output(raw)
    assert parsed["mentions"][0]["instrument_type"] == "x-ray diffractometer"
    assert parse_output("not json") is None


class TestLocateEvidence:
    SOURCE = "2.2. Characterization\nXRD patterns were re-\ncorded on a Rigaku   SmartLab diffractometer (Tokyo, Japan).\nSEM images..."

    def test_exact_quote_across_line_breaks_and_hyphenation(self):
        match = locate_evidence("XRD patterns were recorded on a Rigaku SmartLab diffractometer", self.SOURCE)
        assert match.verified and match.score == 100 and match.start is not None

    def test_minor_differences_still_verify(self):
        assert locate_evidence("XRD patterns were recorded on a Rigaku SmartLab diffractometer (Tokyo, Japan)", self.SOURCE).verified

    def test_invented_quote_fails(self):
        match = locate_evidence("characterized by 1H-NMR, Mass spectroscopy, HPLC (UV)", self.SOURCE)
        assert not match.verified

    def test_empty_evidence_fails(self):
        assert not locate_evidence("", self.SOURCE).verified
