"""OpenAI Batch API backend for the v1 extraction (GPT-6 Luna read part of the 2026 articles).

Same contract as the Claude path: the system prompt and JSON schema from v1/spec.py (strict structured outputs), the
same paper text, and results rows in the same format as run_batch.collect writes, so tables, scoring and the spend
ledger work unchanged. Usage is mapped to the Claude field names: input_tokens (uncached prompt tokens),
cache_read_input_tokens (OpenAI's automatically cached prompt prefix) and output_tokens (including reasoning tokens).

Needs OPENAI_API_KEY.
"""

from __future__ import annotations

import io
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

ENDPOINT = "/v1/chat/completions"
MAX_FILE_BYTES = 190 * 1024 * 1024  # the Batch API accepts input files up to 200 MB
MAX_FILE_REQUESTS = 50_000
TERMINAL = {"completed", "failed", "expired", "cancelled"}
# finish_reason -> the Claude stop_reason names the rest of the pipeline expects
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def client():
    from openai import OpenAI

    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url="https://api.openai.com/v1",
                  max_retries=2)


def build_request(custom_id: str, config: dict, system: str, text: str, schema: dict, max_output_tokens: int) -> dict:
    body = {
        "model": config["model"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "instrument_mentions", "strict": True, "schema": schema}},
        "max_completion_tokens": max_output_tokens,
    }
    if config.get("effort"):
        body["reasoning_effort"] = config["effort"]
    return {"custom_id": custom_id, "method": "POST", "url": ENDPOINT, "body": body}


def count_tokens(request: dict) -> int:
    """Prompt tokens for a request, counted locally with the o200k tokenizer (plus a few tokens of message framing)."""
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    return sum(len(encoding.encode(m["content"])) + 4 for m in request["body"]["messages"]) + 3


def create_batch(api, requests: Sequence[dict], metadata: Optional[Dict[str, str]] = None) -> str:
    """Upload one JSONL input file and create a batch for it; returns the batch id."""
    payload = "".join(json.dumps(r) + "\n" for r in requests).encode()
    uploaded = api.files.create(file=("requests.jsonl", io.BytesIO(payload)), purpose="batch")
    batch = api.with_options(max_retries=0).batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT,
                                                           completion_window="24h", metadata=metadata or None)
    return batch.id


def batch_ended(api, batch_id: str) -> bool:
    return api.batches.retrieve(batch_id).status in TERMINAL


def processing_requests(api, batch_id: str) -> int:
    batch = api.batches.retrieve(batch_id)
    if batch.status in TERMINAL:
        return 0
    counts = batch.request_counts
    return max(0, (counts.total or 0) - (counts.completed or 0) - (counts.failed or 0)) if counts else 0


def _lines(api, file_id: Optional[str]) -> Iterable[dict]:
    if not file_id:
        return []
    return [json.loads(line) for line in api.files.content(file_id).text.splitlines() if line.strip()]


def normalize_usage(usage: Optional[dict]) -> Optional[dict]:
    if not usage:
        return None
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return {"input_tokens": (usage.get("prompt_tokens") or 0) - cached, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached, "output_tokens": usage.get("completion_tokens") or 0,
            "reasoning_tokens": ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0}


def normalize_line(line: dict) -> dict:
    """One output/error-file line -> {custom_id, status, stop_reason, text, usage, model}."""
    response = line.get("response") or {}
    body = response.get("body") or {}
    if line.get("error") or response.get("status_code", 200) != 200 or not body.get("choices"):
        return {"custom_id": line["custom_id"], "status": "errored", "stop_reason": None, "text": None, "usage": None,
                "model": body.get("model"), "error": line.get("error") or body.get("error")}
    choice = body["choices"][0]
    message = choice.get("message") or {}
    stop = "refusal" if message.get("refusal") else STOP_REASONS.get(choice.get("finish_reason"), choice.get("finish_reason"))
    return {"custom_id": line["custom_id"], "status": "succeeded", "stop_reason": stop, "text": message.get("content") or "",
            "usage": normalize_usage(body.get("usage")), "model": body.get("model"), "error": None}


def results(api, batch_id: str) -> List[dict]:
    batch = api.batches.retrieve(batch_id)
    rows = [normalize_line(line) for line in list(_lines(api, batch.output_file_id)) + list(_lines(api, batch.error_file_id))]
    if batch.status != "completed" and not rows:
        raise SystemExit(f"OpenAI batch {batch_id} ended with status {batch.status}: {batch.errors}")
    return rows


class TokenBucket:
    """Client-side pacing under the per-minute token limit (OpenAI reserves max(max_completion_tokens, prompt) per request)."""

    def __init__(self, per_minute: float, clock=None, sleep=None):
        import threading
        import time

        self.rate = per_minute / 60.0
        self.capacity = per_minute / 6.0  # at most ten seconds' worth in a burst
        self.level = self.capacity
        self.clock, self.sleep = clock or time.monotonic, sleep or time.sleep
        self.last = self.clock()
        self.lock = threading.Lock()

    def take(self, n: float) -> None:
        n = min(n, self.capacity)
        while True:
            with self.lock:
                now = self.clock()
                self.level = min(self.capacity, self.level + (now - self.last) * self.rate)
                self.last = now
                if self.level >= n:
                    self.level -= n
                    return
                wait = (n - self.level) / self.rate
            self.sleep(wait)


def reserved_tokens(request: dict) -> int:
    """What OpenAI's rate limiter counts for a request: the larger of the output cap and the prompt estimate."""
    body = request["body"]
    return max(body.get("max_completion_tokens") or 0, sum(len(m["content"]) for m in body["messages"]) // 3)


def call_standard(api, request: dict) -> dict:
    """One standard-API call -> a line shaped like a Batch output-file line (so normalize_line handles both).

    The SDK retries 429s and 5xx responses (neither is billed); any other error becomes an errored row.
    """
    try:
        response = api.chat.completions.create(**request["body"])
        return {"custom_id": request["custom_id"], "error": None, "response": {"status_code": 200, "body": response.model_dump()}}
    except Exception as exc:  # recorded per paper; never stops the shard
        return {"custom_id": request["custom_id"], "error": {"type": type(exc).__name__, "message": str(exc)[:500]}, "response": None}


def run_standard(api, requests: Sequence[dict], partial_path, tokens_per_minute: float, workers: int = 64,
                 call=call_standard) -> List[dict]:
    """Send requests on the standard API, paced under the token limit; resumable via an append-only partial file."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    partial_path = Path(partial_path)
    done: Dict[str, dict] = {}
    if partial_path.exists():
        for line in partial_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:  # a line cut off by a kill: that request is sent again
                continue
            done[row["custom_id"]] = row
    todo = [r for r in requests if r["custom_id"] not in done]
    bucket, lock = TokenBucket(tokens_per_minute), threading.Lock()
    with partial_path.open("a") as handle:
        def one(request: dict) -> None:
            bucket.take(reserved_tokens(request))
            line = call(api, request)
            with lock:
                handle.write(json.dumps(line) + "\n")
                handle.flush()
                done[line["custom_id"]] = line

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, todo))
    return [normalize_line(done[r["custom_id"]]) for r in requests if r["custom_id"] in done]
