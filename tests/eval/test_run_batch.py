"""Tests for the model-comparison batch runner (no network)."""

import json

from instrument_dataset.eval.run_batch import CONFIGS, batch_cost, build_request, merge_rows, paper_text, refused_keys, split_custom_id


def test_refused_keys_and_merge_rows_replace_only_rerun_papers():
    rows = [{"key": "A", "stop_reason": "end_turn", "output": {"mentions": []}},
            {"key": "B", "stop_reason": "refusal", "output": None}]
    assert refused_keys(rows) == ["B"]
    merged = merge_rows(rows, [{"key": "B", "stop_reason": "end_turn", "output": {"mentions": []}, "served_by": "claude-opus-4-8"}])
    assert [r["key"] for r in merged] == ["A", "B"]
    assert merged[1]["served_by"] == "claude-opus-4-8" and merged[0] is rows[0]
from instrument_dataset.v1.spec import REFERENCE_ADDENDUM, SCHEMA


def _paper(tmp_path, key="W1", main="2. Methods\nSEM on a Zeiss.\n3. Results\nGood.\n", si=None):
    folder = tmp_path / key
    (folder / "si").mkdir(parents=True)
    (folder / "main.txt").write_text(main)
    for name, text in (si or {}).items():
        (folder / "si" / name).write_text(text)
    return tmp_path


def test_paper_text_full_and_methods_variants(tmp_path):
    root = _paper(tmp_path, si={"s1.pdf.txt": "SI: XRD on a Rigaku."})
    full = paper_text(root, "W1", "full")
    methods = paper_text(root, "W1", "methods")
    assert "Results" in full and "SUPPLEMENTARY FILE: s1.pdf" in full
    assert "Results" not in methods and "Zeiss" in methods and "Rigaku" in methods


def test_methods_variant_falls_back_to_full_text_without_headings(tmp_path):
    root = _paper(tmp_path, main="No section headings, just a SEM on a Zeiss.")
    assert "Zeiss" in paper_text(root, "W1", "methods")


def test_build_request_uses_structured_output_effort_and_reference_prompt():
    request = build_request("opus_ref", "W123", "paper text")
    assert request["custom_id"] == "opus_ref__W123" and split_custom_id(request["custom_id"]) == ("opus_ref", "W123")
    params = request["params"]
    assert params["model"] == CONFIGS["opus_ref"]["model"]
    assert params["output_config"] == {"effort": CONFIGS["opus_ref"]["effort"], "format": {"type": "json_schema", "schema": SCHEMA}}
    assert params["system"][0]["text"].endswith(REFERENCE_ADDENDUM.strip())
    assert params["messages"] == [{"role": "user", "content": "paper text"}]
    assert "fallbacks" not in params  # the Batches API rejects server-side fallbacks


def test_candidate_prompts_do_not_carry_the_reference_addendum():
    params = build_request("haiku_low_full", "W1", "t")["params"]
    assert REFERENCE_ADDENDUM.strip() not in params["system"][0]["text"]


def test_config_names_are_valid_custom_id_prefixes():
    import re
    for name in CONFIGS:
        assert re.fullmatch(r"[a-z0-9_]+", name) and "__" not in name


def test_batch_cost_uses_batch_prices_and_cache_rates():
    usage = {"input_tokens": 10_000, "output_tokens": 1_000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 10_000}
    cost = batch_cost("claude-haiku-5-5", usage)
    assert abs(cost - (10_000 * 0.05 + 10_000 * 0.005 + 1_000 * 0.25) / 1e6) < 1e-12


def test_haiku_long_prompts_are_priced_at_the_higher_tier():
    usage = {"input_tokens": 150_000, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert abs(batch_cost("claude-haiku-5-5", usage) - 150_000 * 0.25 / 1e6) < 1e-12
    assert abs(batch_cost("claude-sonnet-5-5", usage) - 150_000 * 1.00 / 1e6) < 1e-12
