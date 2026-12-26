"""Run extraction configs on the test set through the Claude Message Batches API (50% of standard prices).

    python -m instrument_dataset.eval.run_batch estimate --configs opus_ref haiku_low_full ...   # count tokens, project cost
    python -m instrument_dataset.eval.run_batch submit   --configs ... --max-usd 60              # refuses if projected > budget
    python -m instrument_dataset.eval.run_batch collect  --configs ...                           # wait, then write results
    python -m instrument_dataset.eval.run_batch rerun-refusals --configs opus_ref --max-usd 8    # refused papers, with fallback

Needs PIPELINE_ANTHROPIC_API_KEY and, for the OpenAI configs, OPENAI_API_KEY.
ANTHROPIC_BASE_URL is deliberately ignored: requests go to https://api.anthropic.com.
Outputs: data/testset/runs/<config>.batch.json and <config>.results.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from instrument_dataset.eval.spend import LEDGER, budget_usd, check_budget, record
from instrument_dataset.fulltext.text import methods_excerpt
from instrument_dataset.v1.spec import PROMPT_VERSION, REFERENCE_ADDENDUM, SCHEMA, SYSTEM_PROMPT, build_paper_input, parse_output

# PDF-extracted science text runs 1.6-2.2 characters per token (measured with count_tokens), so 160k characters
# stays under Haiku 5.5's 100K-token price tier even for the densest papers. Truncates 11 of the 298 test papers,
# always at the end of the supplementary files.
MAX_INPUT_CHARS = 160_000
MAX_OUTPUT_TOKENS = 32_000
# expected_output_tokens: measured on 3 papers per config (standard API), rounded up ~10%.
CONFIGS: Dict[str, dict] = {
    "opus_ref": {"model": "claude-opus-5-5", "effort": "high", "input": "full", "reference": True, "expected_output_tokens": 4_500},
    "sonnet_med_full": {"model": "claude-sonnet-5-5", "effort": "medium", "input": "full", "expected_output_tokens": 2_300},
    "haiku_low_full": {"model": "claude-haiku-5-5", "effort": "low", "input": "full", "expected_output_tokens": 2_100},
    "haiku_med_full": {"model": "claude-haiku-5-5", "effort": "medium", "input": "full", "expected_output_tokens": 4_500},
    "haiku_low_methods": {"model": "claude-haiku-5-5", "effort": "low", "input": "methods", "expected_output_tokens": 2_100},
    # OpenAI's Haiku-equivalent tier (same batch prices), used for part of the 2026 articles.
    # expected_output_tokens: 2,013 measured on 97 papers, +10%.
    "luna_med_full": {"provider": "openai", "model": "gpt-6-luna", "effort": "medium", "input": "full", "expected_output_tokens": 2_200},
    # Luna on the standard API (2x batch price), for accounts whose batch queue limit is below a shard. Output capped at 12K tokens (max seen on 97 papers: 9,258)
    # because OpenAI's per-minute limit reserves the output cap for every request.
    "luna_med_std": {"provider": "openai", "api": "standard", "model": "gpt-6-luna", "effort": "medium", "input": "full",
                     "expected_output_tokens": 2_200, "max_output_tokens": 12_000},
    "terra_med_full": {"provider": "openai", "model": "gpt-6.1-terra", "effort": "medium", "input": "full", "expected_output_tokens": 4_500},
}
# Batch prices per million tokens (input, output) = 50% of list price; Haiku 5.5 costs 5x more above 100K prompt tokens.
BATCH_PRICES = {
    "claude-opus-5-5": [(None, 2.00, 10.00)],
    "claude-sonnet-5-5": [(None, 1.00, 5.00)],
    "claude-haiku-5-5": [(100_000, 0.05, 0.25), (None, 0.25, 1.25)],
    "claude-opus-4-8": [(None, 2.50, 12.50)],  # server-side fallback target for refusals
    # OpenAI Batch prices (developers.openai.com/api/docs/pricing, read 2026-12-16): input, output, cached input; the long
    # tier above 272K prompt tokens is never reached (MAX_INPUT_CHARS keeps prompts near 100K tokens).
    "gpt-6-luna": [(272_000, 0.05, 0.25, 0.005), (None, 0.10, 0.375, 0.01)],
    "gpt-6.1-terra": [(272_000, 0.50, 2.50, 0.025), (None, 1.00, 3.75, 0.05)],
}
MAX_BATCH_BYTES = 200 * 1024 * 1024  # the Batches API accepts up to 256 MB / 100,000 requests per batch
MAX_BATCH_REQUESTS = 10_000
CREATE_SPACING_S = 10.0  # pause between batch creates, to stay well under the Batches API request rate
STANDARD_API_MULTIPLIER = 2  # standard (non-batch) API costs twice the batch price
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACKS = [{"model": "claude-opus-4-8", "thinking": {"type": "adaptive"}}]
CACHE_WRITE, CACHE_READ = 1.25, 0.10


def paper_text(testset: Path, key: str, variant: str) -> str:
    folder = testset / key
    main = (folder / "main.txt").read_text()
    if variant == "methods":
        main = methods_excerpt(main) or main
    supplementary = [(p.name.removesuffix(".txt"), p.read_text()) for p in sorted((folder / "si").glob("*.txt"))]
    return build_paper_input(main, supplementary, MAX_INPUT_CHARS)[0]


def system_text(config: dict) -> str:
    return SYSTEM_PROMPT + (REFERENCE_ADDENDUM if config.get("reference") else "")


def build_request(config_name: str, key: str, text: str) -> dict:
    config = CONFIGS[config_name]
    if provider(config_name) == "openai":
        from instrument_dataset.eval import openai_batch

        return openai_batch.build_request(f"{config_name}__{key}", config, system_text(config), text, SCHEMA,
                                          config.get("max_output_tokens", MAX_OUTPUT_TOKENS))
    return {
        "custom_id": f"{config_name}__{key}",
        "params": {
            "model": config["model"],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": [{"type": "text", "text": system_text(config), "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": text}],
            "output_config": {"effort": config["effort"], "format": {"type": "json_schema", "schema": SCHEMA}},
        },
    }


def chunk_requests(requests: Sequence[dict], max_bytes: int = MAX_BATCH_BYTES, max_requests: int = MAX_BATCH_REQUESTS) -> List[List[dict]]:
    """Split requests into batches that stay under the API's size and count limits, preserving order."""
    chunks: List[List[dict]] = [[]]
    size = 0
    for request in requests:
        n = len(json.dumps(request))
        if chunks[-1] and (size + n > max_bytes or len(chunks[-1]) >= max_requests):
            chunks.append([])
            size = 0
        chunks[-1].append(request)
        size += n
    return [c for c in chunks if c]


def split_custom_id(custom_id: str) -> Tuple[str, str]:
    config, key = custom_id.split("__", 1)
    return config, key


def batch_cost(model: str, usage: dict) -> float:
    """Batch cost in USD. A price tier is (prompt limit, input, output) or, with an explicit cached-input rate, a 4-tuple."""
    prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tier = next(t for t in BATCH_PRICES[model] if t[0] is None or prompt <= t[0])
    rate_in, rate_out = tier[1], tier[2]
    rate_cached = tier[3] if len(tier) > 3 else rate_in * CACHE_READ
    return ((usage.get("input_tokens") or 0) * rate_in + (usage.get("cache_creation_input_tokens") or 0) * rate_in * CACHE_WRITE
            + (usage.get("cache_read_input_tokens") or 0) * rate_cached + (usage.get("output_tokens") or 0) * rate_out) / 1e6


def provider(config_name: str) -> str:
    return CONFIGS[config_name].get("provider", "anthropic")


def is_standard(config_name: str) -> bool:
    return CONFIGS[config_name].get("api") == "standard"


def config_cost(config_name: str, model: str, usage: dict) -> float:
    """Cost of one request: batch price, doubled for configs that run on the standard API."""
    return batch_cost(model, usage) * (STANDARD_API_MULTIPLIER if is_standard(config_name) else 1)


OPENAI_TOKENS_PER_MINUTE = float(os.environ.get("PIPELINE_OPENAI_TPM", "1600000"))  # 80% of a 2M TPM limit


def _client():
    import anthropic

    key = os.environ.get("PIPELINE_ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("PIPELINE_ANTHROPIC_API_KEY is not set.")
    return anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com")


def _keys(manifest: Path) -> List[str]:
    return [row["key"] for row in csv.DictReader(manifest.open())]


def estimate(configs: Sequence[str], manifest: Path, testset: Path, sample: int = 25) -> Dict[str, float]:
    """Count input tokens on a random sample of papers per config; project cost with the calibrated output tokens."""
    keys = _keys(manifest)
    client = _client() if any(provider(name) == "anthropic" for name in configs) else None
    picks = random.Random(0).sample(keys, min(sample, len(keys)))
    projected: Dict[str, float] = {}
    for name in configs:
        config = CONFIGS[name]
        costs = []
        for key in picks:
            request = build_request(name, key, paper_text(testset, key, config["input"]))
            if provider(name) == "openai":
                from instrument_dataset.eval import openai_batch

                input_tokens = openai_batch.count_tokens(request)
            else:
                params = request["params"]
                input_tokens = client.messages.count_tokens(**{k: v for k, v in params.items() if k != "max_tokens"}).input_tokens
            usage = {"input_tokens": input_tokens, "output_tokens": config["expected_output_tokens"]}
            costs.append(config_cost(name, config["model"], usage))
        projected[name] = sum(costs) / len(costs) * len(keys)
        print(f"{name:20s} {config['model']:18s} effort={config['effort']:6s} projected ${projected[name]:7.2f} for {len(keys)} papers")
    print(f"{'total':20s} {'':18s} {'':13s} projected ${sum(projected.values()):7.2f}")
    return projected


def submit(configs: Sequence[str], manifest: Path, testset: Path, runs: Path, max_usd: float) -> None:
    projected = estimate(configs, manifest, testset)
    if sum(projected.values()) > max_usd:
        raise SystemExit(f"Projected ${sum(projected.values()):.2f} exceeds --max-usd {max_usd}; nothing submitted.")
    # Cumulative cap across all paid runs. A partially submitted config already has its projection in the ledger.
    def recorded(name: str) -> bool:
        path = runs / f"{name}.batch.json"
        return path.exists() and bool(json.loads(path.read_text()).get("batch_ids"))

    new = sum(v for name, v in projected.items() if not recorded(name))
    check_budget(LEDGER, new, budget_usd())
    keys = _keys(manifest)
    runs.mkdir(parents=True, exist_ok=True)
    for name in configs:
        state = runs / f"{name}.batch.json"
        if state.exists() and json.loads(state.read_text()).get("complete", True):
            print(f"{name}: already submitted ({_batch_ids(json.loads(state.read_text()))}), skipping")
            continue
        requests = [build_request(name, key, paper_text(testset, key, CONFIGS[name]["input"])) for key in keys]
        base = {"config": name, **CONFIGS[name], "prompt_version": PROMPT_VERSION, "papers": len(keys),
                "submitted_at": datetime.now(timezone.utc).isoformat(), "manifest": str(manifest), "testset": str(testset)}
        what = f"submit {name} ({len(keys)} papers, {manifest})"
        if is_standard(name):  # requests are sent by collect (resumable); submit only records the run and its projection
            run_id = f"std-{name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
            done = {**base, "batch_ids": [run_id], "chunk_sizes": [len(requests)], "complete": True}
            state.write_text(json.dumps(done, indent=2))
            record(LEDGER, run_id=run_id, what=what, projected_usd=projected[name])
        elif provider(name) == "openai":
            from instrument_dataset.eval import openai_batch

            api = openai_batch.client()
            chunks = chunk_requests(requests, openai_batch.MAX_FILE_BYTES, openai_batch.MAX_FILE_REQUESTS)
            done = create_batches(None, chunks, state, base, what, projected[name], create=lambda chunk: openai_batch.create_batch(api, chunk),
                                  rate_limit_error=_openai_rate_limit_error())
        else:
            done = create_batches(_client(), chunk_requests(requests), state, base, what, projected[name])
        print(f"{name}: submitted {len(done['batch_ids'])} batch(es) {done['batch_ids']} with {len(keys)} requests")


class SubmitThrottled(Exception):
    """The Batches API answered 429 before creating a batch: nothing was charged, progress is saved."""

    def __init__(self, retry_after: int):
        super().__init__(f"Batches API rate limit; retry after {retry_after}s")
        self.retry_after = retry_after


def _openai_rate_limit_error():
    import openai

    return openai.RateLimitError


def create_batches(client, chunks: Sequence[Sequence[dict]], state_path: Path, base_state: dict, what: str, projected_usd: float,
                   ledger: Path = LEDGER, sleep=time.sleep, rate_limit_error=None, create=None) -> dict:
    """Create one batch per chunk, saving the ids after each, so a crash or a 429 never creates (and pays for) a batch twice.

    SDK retries are off for the create call: a timed-out create may still have created the batch. Before each create a
    `pending_create` marker is saved; if a create fails in any way other than a 429, the marker stays and a resume refuses
    until someone checks the account's batch list and reconciles the state file by hand.
    """
    if rate_limit_error is None:
        import anthropic

        rate_limit_error = anthropic.RateLimitError
    sizes = [len(c) for c in chunks]
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("pending_create"):
            raise SystemExit(f"{state_path}: a batch create for chunk {state['pending_create']['chunk']} may or may not have "
                             f"succeeded (started {state['pending_create']['at']}). List the account's batches, reconcile "
                             f"batch_ids by hand, remove pending_create, then resume.")
        if state.get("chunk_sizes") != sizes:
            raise SystemExit(f"{state_path}: chunk sizes changed since the partial submit ({state.get('chunk_sizes')} vs {sizes}); not resuming.")
    else:
        state = {**base_state, "batch_ids": [], "chunk_sizes": sizes, "complete": False}

    def save() -> None:
        state_path.write_text(json.dumps(state, indent=2))

    if create is None:
        creator = client.with_options(max_retries=0).messages.batches
        create = lambda chunk: creator.create(requests=chunk).id  # noqa: E731
    for i in range(len(state["batch_ids"]), len(chunks)):
        if i:
            sleep(CREATE_SPACING_S)
        state["pending_create"] = {"chunk": i, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        save()
        try:
            batch_id = create(chunks[i])
        except rate_limit_error as exc:  # a 429 is a definite "not created"
            state.pop("pending_create")
            save()
            raise SubmitThrottled(_retry_after(exc)) from exc
        state["batch_ids"].append(batch_id)
        state.pop("pending_create")
        save()
        if i == 0:  # one projection for the whole submit, keyed like collect's actual cost
            record(ledger, run_id=batch_id, what=what, projected_usd=projected_usd)
    state["complete"] = True
    save()
    return state


def _retry_after(exc) -> int:
    try:
        return max(1, int(float(exc.response.headers.get("retry-after", "60"))))
    except (AttributeError, TypeError, ValueError):
        return 60


def _batch_ids(state: dict) -> List[str]:
    return state.get("batch_ids") or [state["batch_id"]]  # older state files hold a single batch_id


def collect(configs: Sequence[str], runs: Path, poll_s: int = 60) -> None:
    for name in configs:
        if provider(name) == "openai":
            _collect_openai(name, runs, poll_s)
            continue
        client = _client()
        state = json.loads((runs / f"{name}.batch.json").read_text())
        for batch_id in _batch_ids(state):
            while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
                print(f"{name}: {batch_id} {batch.processing_status}, {batch.request_counts.processing} processing")
                time.sleep(poll_s)
        total_cost, rows = 0.0, []
        for result in (r for batch_id in _batch_ids(state) for r in client.messages.batches.results(batch_id)):
            _, key = split_custom_id(result.custom_id)
            row = {"key": key, "config": name, "status": result.result.type, "stop_reason": None, "usage": None, "output": None, "raw_text": None}
            if result.result.type == "succeeded":
                message = result.result.message
                text = next((b.text for b in message.content if b.type == "text"), "")
                usage = message.usage.model_dump()
                total_cost += batch_cost(state["model"], usage)
                row.update(stop_reason=message.stop_reason, usage=usage, model=message.model,
                           output=parse_output(text) if message.stop_reason == "end_turn" else None,
                           raw_text=None if message.stop_reason == "end_turn" else text)
            rows.append(row)
        with (runs / f"{name}.results.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        ok = sum(r["output"] is not None for r in rows)
        if not state.get("cost_recorded"):  # collect can be re-run safely; the actual cost is recorded once
            record(LEDGER, run_id=_batch_ids(state)[0], what=f"collect {name}", actual_usd=round(total_cost, 4))
            state["cost_recorded"] = True
            (runs / f"{name}.batch.json").write_text(json.dumps(state, indent=2))
        print(f"{name}: {ok}/{len(rows)} parsed, cost ${total_cost:.2f}, stop reasons "
              f"{dict((s, sum(r['stop_reason'] == s for r in rows)) for s in {r['stop_reason'] for r in rows})}")


def openai_rows(name: str, model: str, normalized: Sequence[dict], cost=None) -> Tuple[List[dict], float]:
    """OpenAI result lines (openai_batch.normalize_line) -> results rows in the Claude format, and their total cost."""
    rows, total = [], 0.0
    for r in normalized:
        _, key = split_custom_id(r["custom_id"])
        row = {"key": key, "config": name, "status": r["status"], "stop_reason": r["stop_reason"], "usage": r["usage"],
               "output": None, "raw_text": None, "model": r["model"] or model}
        if r["usage"]:
            total += (cost or batch_cost)(model, r["usage"])
        if r["status"] == "succeeded":
            parsed = parse_output(r["text"]) if r["stop_reason"] == "end_turn" else None
            row.update(output=parsed, raw_text=None if parsed is not None else r["text"])
        rows.append(row)
    return rows, total


def _collect_openai(name: str, runs: Path, poll_s: int) -> None:
    from instrument_dataset.eval import openai_batch

    api = openai_batch.client()
    state_path = runs / f"{name}.batch.json"
    state = json.loads(state_path.read_text())
    if is_standard(name):
        testset = Path(state["testset"])
        requests = [build_request(name, key, paper_text(testset, key, CONFIGS[name]["input"])) for key in _keys(Path(state["manifest"]))]
        normalized = openai_batch.run_standard(api, requests, runs / f"{name}.partial.jsonl", OPENAI_TOKENS_PER_MINUTE)
        rows, total_cost = openai_rows(name, state["model"], normalized, cost=lambda m, u: config_cost(name, m, u))
    else:
        for batch_id in _batch_ids(state):
            while not openai_batch.batch_ended(api, batch_id):
                print(f"{name}: {batch_id} {openai_batch.processing_requests(api, batch_id)} processing")
                time.sleep(poll_s)
        normalized = [r for batch_id in _batch_ids(state) for r in openai_batch.results(api, batch_id)]
        rows, total_cost = openai_rows(name, state["model"], normalized)
    with (runs / f"{name}.results.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    if not state.get("cost_recorded"):
        record(LEDGER, run_id=_batch_ids(state)[0], what=f"collect {name}", actual_usd=round(total_cost, 4))
        state["cost_recorded"] = True
        state_path.write_text(json.dumps(state, indent=2))
    ok = sum(r["output"] is not None for r in rows)
    print(f"{name}: {ok}/{len(rows)} parsed, cost ${total_cost:.2f}, stop reasons "
          f"{dict((s, sum(r['stop_reason'] == s for r in rows)) for s in {r['stop_reason'] for r in rows})}")


def batches_ended(config_name: str, batch_ids: Sequence[str], client=None) -> bool:
    if is_standard(config_name):
        raise ValueError("standard-API configs have no batches; the caller tracks their worker")
    if provider(config_name) == "openai":
        from instrument_dataset.eval import openai_batch

        api = openai_batch.client()
        return all(openai_batch.batch_ended(api, b) for b in batch_ids)
    client = client or _client()
    return all(client.messages.batches.retrieve(b).processing_status == "ended" for b in batch_ids)


def processing_requests(config_name: str, batch_ids: Sequence[str], client=None) -> int:
    if is_standard(config_name):
        return 0
    if provider(config_name) == "openai":
        from instrument_dataset.eval import openai_batch

        api = openai_batch.client()
        return sum(openai_batch.processing_requests(api, b) for b in batch_ids)
    client = client or _client()
    return sum(client.messages.batches.retrieve(b).request_counts.processing for b in batch_ids)


def refused_keys(rows: Sequence[dict]) -> List[str]:
    return [r["key"] for r in rows if r.get("stop_reason") == "refusal"]


def merge_rows(rows: Sequence[dict], replacements: Sequence[dict]) -> List[dict]:
    by_key = {r["key"]: r for r in replacements}
    return [by_key.get(r["key"], r) for r in rows]


def rerun_refusals(config_name: str, testset: Path, runs: Path, max_usd: float, workers: int = 8) -> None:
    """Re-send refused papers on the standard API with server-side fallbacks (not allowed on the Batches API).

    Opus 5.5's bio classifier declines some routine life-science papers; the fallback model (Opus 4.8, with
    adaptive thinking to match the reference's effort) answers instead. Rows record `served_by`.
    """
    from concurrent.futures import ThreadPoolExecutor

    path = runs / f"{config_name}.results.jsonl"
    rows = [json.loads(line) for line in path.open()]
    keys = refused_keys(rows)
    config, client = CONFIGS[config_name], _client()
    print(f"{config_name}: re-running {len(keys)} refused papers with fallback {FALLBACKS[0]['model']}")

    def one(key: str) -> dict:
        params = build_request(config_name, key, paper_text(testset, key, config["input"]))["params"]
        with client.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks=FALLBACKS) as stream:
            message = stream.get_final_message()
        text = next((b.text for b in reversed(message.content) if b.type == "text"), "")
        usage = message.usage.model_dump()
        cost = STANDARD_API_MULTIPLIER * batch_cost(message.model if message.model in BATCH_PRICES else config["model"], usage)
        return {"key": key, "config": config_name, "status": "succeeded", "stop_reason": message.stop_reason, "usage": usage,
                "model": message.model, "served_by": message.model, "rerun": "standard_api_with_fallback", "cost": cost,
                "output": parse_output(text) if message.stop_reason == "end_turn" else None,
                "raw_text": None if message.stop_reason == "end_turn" else text}

    projected = len(keys) * STANDARD_API_MULTIPLIER * batch_cost(config["model"], {"input_tokens": 30_000, "output_tokens": config["expected_output_tokens"]})
    if projected > max_usd:
        raise SystemExit(f"Projected ${projected:.2f} exceeds --max-usd {max_usd}; nothing sent.")
    check_budget(LEDGER, projected, budget_usd())
    with ThreadPoolExecutor(workers) as pool:
        new_rows = list(pool.map(one, keys))
    merged = merge_rows(rows, new_rows)
    with path.open("w") as handle:
        for row in merged:
            handle.write(json.dumps(row) + "\n")
    record(LEDGER, run_id=f"rerun-{config_name}-{datetime.now(timezone.utc).isoformat(timespec='seconds')}",
           what=f"rerun-refusals {config_name} ({len(keys)} papers)", actual_usd=round(sum(r["cost"] for r in new_rows), 4))
    served = dict((m, sum(r["served_by"] == m for r in new_rows)) for m in {r["served_by"] for r in new_rows})
    print(f"{config_name}: {sum(r['output'] is not None for r in new_rows)}/{len(keys)} recovered, served by {served}, "
          f"still refused {sum(r['stop_reason'] == 'refusal' for r in new_rows)}, cost ${sum(r['cost'] for r in new_rows):.2f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["estimate", "submit", "collect", "rerun-refusals"])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--manifest", type=Path, default=Path("instrument_dataset/eval/testset_v1/manifest.csv"))
    parser.add_argument("--testset", type=Path, default=Path("data/testset"))
    parser.add_argument("--runs", type=Path, default=Path("data/testset/runs"))
    parser.add_argument("--max-usd", type=float, default=50.0)
    args = parser.parse_args(argv)
    unknown = set(args.configs) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"Unknown configs: {sorted(unknown)}")
    if args.command == "estimate":
        estimate(args.configs, args.manifest, args.testset)
    elif args.command == "submit":
        submit(args.configs, args.manifest, args.testset, args.runs, args.max_usd)
    elif args.command == "collect":
        collect(args.configs, args.runs)
    else:
        for name in args.configs:
            rerun_refusals(name, args.testset, args.runs, args.max_usd)


if __name__ == "__main__":
    main()
