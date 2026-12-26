import json

import pytest

from instrument_dataset.eval import openai_batch
from instrument_dataset.eval.consistency import pick_keys
from instrument_dataset.eval.run_batch import CONFIGS, batch_cost, build_request, chunk_requests, create_batches, openai_rows, provider
from instrument_dataset.v1.spec import SCHEMA


def _line(custom_id, content, finish="stop", refusal=None, status=200, cached=100):
    return {"custom_id": custom_id, "error": None, "response": {"status_code": status, "body": {
        "model": "gpt-6-luna", "choices": [{"finish_reason": finish, "message": {"content": content, "refusal": refusal}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": cached},
                  "completion_tokens_details": {"reasoning_tokens": 120}}}}}


def test_luna_config_is_openai_and_request_uses_strict_schema():
    assert provider("luna_med_full") == "openai" and provider("haiku_med_full") == "anthropic"
    request = build_request("luna_med_full", "W1", "paper text")
    assert request["custom_id"] == "luna_med_full__W1" and request["url"] == "/v1/chat/completions"
    body = request["body"]
    assert body["model"] == CONFIGS["luna_med_full"]["model"] and body["reasoning_effort"] == "medium"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert [m["role"] for m in body["messages"]] == ["system", "user"] and body["messages"][1]["content"] == "paper text"


def test_usage_maps_to_claude_fields_and_cached_tokens_are_cheaper():
    usage = openai_batch.normalize_usage(_line("x", "{}")["response"]["body"]["usage"])
    assert usage == {"input_tokens": 900, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 100,
                     "output_tokens": 300, "reasoning_tokens": 120}
    assert batch_cost("gpt-6-luna", usage) == pytest.approx((900 * 0.05 + 100 * 0.005 + 300 * 0.25) / 1e6)
    uncached = dict(usage, input_tokens=1000, cache_read_input_tokens=0)
    assert batch_cost("gpt-6-luna", uncached) > batch_cost("gpt-6-luna", usage)


def test_claude_price_tiers_are_unchanged():
    usage = {"input_tokens": 50_000, "output_tokens": 1_000}
    assert batch_cost("claude-haiku-5-5", usage) == pytest.approx((50_000 * 0.05 + 1_000 * 0.25) / 1e6)


def test_result_lines_become_claude_style_rows():
    good = json.dumps({"document_type": "original_research", "mentions": []})
    lines = [_line("luna_med_full__W1", good), _line("luna_med_full__W2", "{", finish="length"),
             _line("luna_med_full__W3", None, refusal="I can't help with that"),
             {"custom_id": "luna_med_full__W4", "error": {"code": "server_error"}, "response": None}]
    rows, cost = openai_rows("luna_med_full", "gpt-6-luna", [openai_batch.normalize_line(l) for l in lines])
    by_key = {r["key"]: r for r in rows}
    assert by_key["W1"]["output"] == {"document_type": "original_research", "mentions": []}
    assert by_key["W1"]["stop_reason"] == "end_turn" and by_key["W1"]["model"] == "gpt-6-luna"
    assert by_key["W2"]["stop_reason"] == "max_tokens" and by_key["W2"]["output"] is None and by_key["W2"]["raw_text"] == "{"
    assert by_key["W3"]["stop_reason"] == "refusal" and by_key["W3"]["output"] is None
    assert by_key["W4"]["status"] == "errored" and by_key["W4"]["usage"] is None
    assert cost == pytest.approx(3 * batch_cost("gpt-6-luna", rows[0]["usage"]))


def test_openai_chunks_respect_file_limits():
    requests = [build_request("luna_med_full", f"W{i}", "x" * 100) for i in range(5)]
    chunks = chunk_requests(requests, max_bytes=openai_batch.MAX_FILE_BYTES, max_requests=2)
    assert [len(c) for c in chunks] == [2, 2, 1]


def test_create_batches_accepts_a_provider_create_function(tmp_path):
    created = []

    def create(chunk):
        created.append(len(chunk))
        return f"batch_{len(created)}"

    state = create_batches(None, [[{"a": 1}], [{"b": 2}]], tmp_path / "s.json", {"config": "luna_med_full"}, "submit luna (2 papers, m)",
                           1.0, ledger=tmp_path / "ledger.jsonl", sleep=lambda s: None, rate_limit_error=KeyError, create=create)
    assert state["batch_ids"] == ["batch_1", "batch_2"] and state["complete"] and created == [1, 1]
    ledger = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert ledger == [{**ledger[0], "run_id": "batch_1", "projected_usd": 1.0}]


def test_pick_keys_takes_only_successful_extractions_and_is_reproducible():
    rows = [{"key": f"W{i}", "output": {"mentions": []} if i % 2 else None} for i in range(10)]
    assert pick_keys(rows, 3) == pick_keys(rows, 3)
    assert set(pick_keys(rows, 10)) == {"W1", "W3", "W5", "W7", "W9"}


def test_standard_config_costs_twice_batch_and_caps_output():
    from instrument_dataset.eval.run_batch import config_cost, is_standard

    assert is_standard("luna_med_std") and not is_standard("luna_med_full")
    usage = {"input_tokens": 10_000, "output_tokens": 2_000}
    assert config_cost("luna_med_std", "gpt-6-luna", usage) == pytest.approx(2 * batch_cost("gpt-6-luna", usage))
    assert build_request("luna_med_std", "W1", "t")["body"]["max_completion_tokens"] == 12_000


def test_token_bucket_waits_when_empty():
    t = [0.0]
    slept = []
    bucket = openai_batch.TokenBucket(600, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    bucket.take(100)  # capacity is 100 (ten seconds at 10/s)
    bucket.take(50)
    assert slept and sum(slept) == pytest.approx(5.0)


def test_run_standard_resumes_from_the_partial_file(tmp_path):
    good = json.dumps({"document_type": "other", "mentions": []})
    requests = [build_request("luna_med_std", f"W{i}", "x") for i in range(3)]
    partial = tmp_path / "p.jsonl"
    partial.write_text(json.dumps(_line(requests[0]["custom_id"], good)) + "\n" + '{"cut')
    sent = []

    def call(api, request):
        sent.append(request["custom_id"])
        return _line(request["custom_id"], good)

    rows = openai_batch.run_standard(None, requests, partial, tokens_per_minute=1e9, workers=2, call=call)
    assert sorted(sent) == ["luna_med_std__W1", "luna_med_std__W2"]
    assert [r["custom_id"] for r in rows] == [r["custom_id"] for r in requests] and all(r["stop_reason"] == "end_turn" for r in rows)
