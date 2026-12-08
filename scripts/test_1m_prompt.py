#!/usr/bin/env python3
"""Standalone ~1M-token prompt test for a running kimi-fast cluster.

Python 3 standard library only (zero external dependencies).

Flow:
  1. Health and model discovery (`/health`, `/v1/models`); an explicit `--model` must be listed,
     and an advertised `max_model_len` must fit `--max-prompt-tokens` plus `--max-tokens`.
  2. Calibration: one small cold request with the same synthetic filler measures the exact
     characters-per-token ratio from `usage.prompt_tokens`.
  3. Main request: a synthetic ~990K-token prompt (default window 980,000..1,000,000 tokens)
     with one unique needle at `--needle-depth`, streamed with T=0.
  4. Checks: exact needle recall (the stripped answer equals the code), valid completion,
     prompt length inside the window, cold prefill (cached_tokens == 0), and zero server errors
     (HTTP 200, no SSE error frame, terminal `data: [DONE]` frame, healthy before and after,
     `/metrics` request/finish counters advanced by exactly one, and, with `--server-log`, no
     new error lines in the server log; a missing, rotated, or truncated log fails the check).

Exit code: 0 = all checks passed, 1 = a check failed, 2 = setup or transport error.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_URL = "http://127.0.0.1:8199"
NEEDLE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
LOG_ERROR_RE = re.compile(
    r"(?i)(\berror\b|\bpanic|\bfatal\b|segmentation fault|illegal (memory|address)|"
    r"\babort(ed)?\b|cuda(error|_error)|out of memory|\boom\b)"
)


@dataclass
class StreamResult:
    status: int = 0
    content: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    sse_errors: List[str] = field(default_factory=list)
    done: bool = False  # Terminal `data: [DONE]` frame received
    ttft_s: float = 0.0
    total_s: float = 0.0

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def cached_tokens(self) -> int:
        details = self.usage.get("prompt_tokens_details") or {}
        return int(details.get("cached_tokens") or 0)


# ---------------------------------------------------------------------------
# Synthetic prompt
# ---------------------------------------------------------------------------

def filler_line(i: int) -> str:
    """Deterministic structured telemetry line; never contains the needle prefix."""
    return (
        f"Entry {i:07d}: group=G{i % 8} latency_us={100 + (i % 50)} "
        f"throughput_gbps={180 + (i % 19)}.{(i * 3) % 10} queue_depth={4 + (i % 12)} "
        f"digest=blk_{(i * 2654435761) & 0xFFFFFFFF:08x} epoch={i // 16} rail={i % 2} status=NOMINAL.\n"
    )


def make_needle(nonce: str) -> Tuple[str, str]:
    """Returns (record_id, code), both derived from the per-run nonce."""
    rng = random.Random(nonce)
    code = "KX-" + "-".join(
        "".join(rng.choice(NEEDLE_ALPHABET) for _ in range(4)) for _ in range(4)
    )
    record_id = f"R{rng.randrange(10000, 99999)}"
    return record_id, code


def build_prompt(nonce: str, n_lines: int, needle_depth: float,
                 record_id: str, code: str) -> Tuple[str, int]:
    """Builds the prompt text and returns (text, needle_line_index)."""
    needle_idx = min(max(int(n_lines * needle_depth), 0), max(n_lines - 1, 0))
    parts: List[str] = [
        f"Session-Nonce: {nonce}\n",
        "The archive below is a long machine log. Exactly one line holds a vault access code.\n\n",
    ]
    for i in range(n_lines):
        if i == needle_idx:
            parts.append(
                f"Entry {i:07d}: AUDIT NOTICE: the vault access code for archive record "
                f"{record_id} is {code}. Keep this code exactly as written.\n"
            )
        else:
            parts.append(filler_line(i))
    parts.append(
        f"\nQuestion: What is the vault access code for archive record {record_id}? "
        "Reply with the code only, exactly as written in the log."
    )
    return "".join(parts), needle_idx


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def http_get(base_url: str, path: str, timeout: float) -> Tuple[int, str]:
    req = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def discover_model(base_url: str, explicit: Optional[str]) -> Tuple[str, int]:
    status, body = http_get(base_url, "/v1/models", 30.0)
    if status != 200:
        raise RuntimeError(f"/v1/models returned HTTP {status}: {body[:300]}")
    models = json.loads(body).get("data") or []
    if not models:
        raise RuntimeError("/v1/models returned no models")
    entry = models[0]
    if explicit:
        entry = next((m for m in models if m.get("id") == explicit), None)
        if entry is None:
            ids = ", ".join(str(m.get("id")) for m in models)
            raise RuntimeError(f"--model {explicit!r} is not served; /v1/models lists: {ids}")
    return str(entry["id"]), int(entry.get("max_model_len") or 0)


def read_metrics(base_url: str) -> Dict[str, float]:
    status, body = http_get(base_url, "/metrics", 30.0)
    if status != 200:
        raise RuntimeError(f"/metrics returned HTTP {status}")
    out: Dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int,
                seed: int, timeout: float) -> StreamResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    res = StreamResult()
    t0 = time.monotonic()
    content: List[str] = []
    reasoning: List[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res.status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    res.done = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    res.sse_errors.append(json.dumps(chunk["error"])[:400])
                    continue
                if isinstance(chunk.get("usage"), dict):
                    res.usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    if ch.get("finish_reason"):
                        res.finish_reason = str(ch["finish_reason"])
                    delta = ch.get("delta") or {}
                    for key, sink in (("content", content), ("reasoning_content", reasoning)):
                        val = delta.get(key)
                        if isinstance(val, str) and val:
                            if not res.ttft_s:
                                res.ttft_s = time.monotonic() - t0
                            sink.append(val)
    except urllib.error.HTTPError as exc:
        res.status = exc.code
        res.sse_errors.append(exc.read().decode("utf-8", errors="replace")[:400])
    except http.client.HTTPException as exc:  # e.g. IncompleteRead on a truncated chunked stream
        res.sse_errors.append(f"transport: {type(exc).__name__}: {exc}"[:400])
    res.total_s = time.monotonic() - t0
    res.content = "".join(content)
    res.reasoning = "".join(reasoning)
    return res


# ---------------------------------------------------------------------------
# Server log scan
# ---------------------------------------------------------------------------

def log_cursor(path: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """Returns (device, inode, size) of the server log, or None without --server-log.
    Raises RuntimeError when the log is missing or unreadable, before the long request starts."""
    if not path:
        return None
    try:
        with open(path, "rb") as fh:
            st = os.fstat(fh.fileno())
    except OSError as exc:
        raise RuntimeError(f"--server-log {path!r} is not readable: {exc}") from exc
    return st.st_dev, st.st_ino, st.st_size


def new_log_errors(path: Optional[str], cursor: Optional[Tuple[int, int, int]],
                   limit: int = 10) -> Tuple[List[str], str]:
    """Returns (error lines written since cursor, problem). A non-empty problem means the log
    could not be scanned completely (missing, replaced by rotation, or truncated)."""
    if not path or cursor is None:
        return [], ""
    dev, ino, start = cursor
    try:
        with open(path, "rb") as fh:
            st = os.fstat(fh.fileno())
            if (st.st_dev, st.st_ino) != (dev, ino):
                return [], f"server log {path!r} was replaced (rotated) during the request"
            if st.st_size < start:
                return [], f"server log {path!r} shrank from {start} to {st.st_size} bytes (truncated)"
            fh.seek(start)
            text = fh.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return [], f"server log {path!r} unreadable after the request: {exc}"
    return [ln.strip()[:240] for ln in text.splitlines() if LOG_ERROR_RE.search(ln)][:limit], ""


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def calibrate(args: argparse.Namespace, model: str) -> float:
    """Measures characters per token with a small cold request whose filler lines are sampled
    across the whole index range of the full-size prompt (line text grows with the index)."""
    full_lines = lines_for_target(args.target_tokens, 3.6)
    stride = max(1, full_lines // args.calib_lines)
    text = (f"Session-Nonce: calib-{uuid.uuid4().hex}\n"
            + "".join(filler_line(i) for i in range(0, full_lines, stride)[:args.calib_lines])
            + "\nQuestion: How many entries report status=NOMINAL? Reply with a number.")
    res = stream_chat(args.url, model, text, 1, args.seed, args.timeout)
    if res.status != 200 or res.sse_errors or not res.done or res.prompt_tokens <= 0:
        raise RuntimeError(
            f"calibration request failed: HTTP {res.status}, errors={res.sse_errors}, "
            f"done={res.done}, prompt_tokens={res.prompt_tokens}"
        )
    cpt = len(text) / float(res.prompt_tokens)
    print(f"[CALIB] {res.prompt_tokens} tokens for {len(text)} chars -> {cpt:.4f} chars/token "
          f"({res.total_s:.1f}s)")
    return cpt


def lines_for_target(target_tokens: int, chars_per_token: float) -> int:
    """Line count whose filler text matches target_tokens; line length grows with the index,
    so the average is re-sampled over the actual index range."""
    n = 64
    for _ in range(3):
        n = max(n, 64)
        ids = range(0, n, max(1, n // 2000))
        avg_line = sum(len(filler_line(i)) for i in ids) / float(len(ids))
        n = max(64, int(target_tokens * chars_per_token / avg_line))
    return n


def normalize_answer(answer: str) -> str:
    """Strips whitespace, one wrapping pair of backticks / quotes / bold markers, and one
    trailing period. Anything else (prose, a quoted-and-rejected code) stays and fails equality."""
    text = answer.strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    for wrap in ("**", "`", '"', "'"):
        if len(text) > 2 * len(wrap) and text.startswith(wrap) and text.endswith(wrap):
            text = text[len(wrap):-len(wrap)].strip()
            if text.endswith("."):
                text = text[:-1].rstrip()
            break
    return text


def evaluate(args: argparse.Namespace, res: StreamResult, code: str,
             m0: Dict[str, float], m1: Dict[str, float], healthy_after: bool,
             log_errors: List[str], log_problem: str) -> List[Tuple[str, bool, str]]:
    def delta(name: str) -> float:
        return m1.get(name, 0.0) - m0.get(name, 0.0)

    answer = res.content.strip()
    recalled = normalize_answer(answer) == code
    hint = " (found only in reasoning)" if (not recalled and code in res.reasoning) else ""
    req_d = delta("tessera:completion_requests_total")
    fin_d = delta("vllm:request_generation_tokens_count")
    return [
        ("HTTP 200 and no SSE error frames", res.status == 200 and not res.sse_errors,
         f"status={res.status} errors={res.sse_errors[:2]}"),
        ("Stream ended with [DONE]", res.done, "terminal frame received" if res.done else "premature EOF"),
        ("Prompt length in window",
         args.min_prompt_tokens <= res.prompt_tokens <= args.max_prompt_tokens,
         f"{res.prompt_tokens} tokens (window {args.min_prompt_tokens}..{args.max_prompt_tokens})"),
        ("Cold prefill (no prefix-cache reuse)", res.cached_tokens == 0, f"cached_tokens={res.cached_tokens}"),
        ("Valid completion",
         bool(answer) and res.completion_tokens >= 1 and res.finish_reason in ("stop", "length"),
         f"finish={res.finish_reason!r} completion_tokens={res.completion_tokens} chars={len(answer)}"),
        ("Exact needle recall", recalled, f"expected {code!r}, got {answer[:120]!r}{hint}"),
        ("Server healthy after request", healthy_after, "/health"),
        ("Metrics: exactly one request started and finished", req_d == 1.0 and fin_d == 1.0,
         f"completion_requests +{req_d:g}, finished +{fin_d:g}"),
        ("Server log clean", not log_errors and not log_problem,
         (log_problem or "; ".join(log_errors[:3]) or
          ("no new error lines" if args.server_log else "skipped (no --server-log)"))),
    ]


def run(args: argparse.Namespace) -> int:
    status, body = http_get(args.url, "/health", 15.0)
    if status != 200:
        print(f"[ERROR] {args.url}/health returned HTTP {status}: {body[:200]}")
        return 2
    log_cursor(args.server_log)  # Fail before calibration when --server-log is missing
    model, max_model_len = discover_model(args.url, args.model)
    print(f"[INFO] {args.url} model={model} max_model_len={max_model_len}")
    if max_model_len and max_model_len < args.max_prompt_tokens + args.max_tokens:
        print(f"[ERROR] max_model_len={max_model_len} is too small for a "
              f"{args.max_prompt_tokens}-token prompt plus {args.max_tokens} output tokens")
        return 2

    cpt = calibrate(args, model)
    nonce = uuid.uuid4().hex
    record_id, code = make_needle(nonce)
    n_lines = lines_for_target(args.target_tokens, cpt)
    prompt, needle_idx = build_prompt(nonce, n_lines, args.needle_depth, record_id, code)
    est = int(len(prompt) / cpt)
    print(f"[INFO] prompt: {len(prompt):,} chars, {n_lines:,} lines, ~{est:,} tokens, "
          f"needle line {needle_idx:,} (depth {args.needle_depth:.2f}), record {record_id}")

    log_start = log_cursor(args.server_log)
    m0 = read_metrics(args.url)
    print(f"[RUN]  submitting ~{est:,}-token prompt (timeout {args.timeout:.0f}s)...")
    res = stream_chat(args.url, model, prompt, args.max_tokens, args.seed, args.timeout)
    time.sleep(1.0)  # let the server publish end-of-request metrics
    healthy_after = http_get(args.url, "/health", 30.0)[0] == 200
    m1 = read_metrics(args.url) if healthy_after else {}
    log_errors, log_problem = new_log_errors(args.server_log, log_start)

    checks = evaluate(args, res, code, m0, m1, healthy_after, log_errors, log_problem)
    prefill_tps = res.prompt_tokens / res.ttft_s if res.ttft_s > 0 else 0.0
    print(f"\n[INFO] TTFT {res.ttft_s:.1f}s (~{prefill_tps:,.0f} prompt tok/s), total {res.total_s:.1f}s")
    print(f"[INFO] answer: {res.content.strip()[:200]!r}\n")
    print("| Check | Result | Details |")
    print("|---|---|---|")
    for name, ok, details in checks:
        print(f"| {name} | {'PASS' if ok else 'FAIL'} | {details} |")
    failed = [name for name, ok, _ in checks if not ok]
    print(f"\n{'ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 0 if not failed else 1


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="~1M-token needle-in-a-haystack prompt test (stdlib only).")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"Server base URL (default: {DEFAULT_URL})")
    ap.add_argument("--model", default=None, help="Model ID (default: first entry of /v1/models)")
    ap.add_argument("--target-tokens", type=int, default=990_000, help="Target prompt tokens (default: 990000)")
    ap.add_argument("--min-prompt-tokens", type=int, default=980_000, help="Lower bound of the prompt window")
    ap.add_argument("--max-prompt-tokens", type=int, default=1_000_000, help="Upper bound of the prompt window")
    ap.add_argument("--needle-depth", type=float, default=0.5, help="Needle position as a fraction (0.0-1.0)")
    ap.add_argument("--max-tokens", type=int, default=64, help="max_tokens for the answer (default: 64)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib-lines", type=int, default=600, help="Filler lines in the calibration prompt (~20K tokens)")
    ap.add_argument("--timeout", type=float, default=7200.0,
                    help="Per-request socket timeout in seconds (default: 7200; 1M prefill can take ~40 min)")
    ap.add_argument("--server-log", default=None, help="Optional server log file scanned for new error lines")
    args = ap.parse_args(argv)
    if args.calib_lines < 1:
        ap.error("--calib-lines must be >= 1")
    if not 0.0 <= args.needle_depth <= 1.0:
        ap.error("--needle-depth must be within [0.0, 1.0]")
    if not args.min_prompt_tokens <= args.target_tokens <= args.max_prompt_tokens:
        ap.error("--target-tokens must lie inside [--min-prompt-tokens, --max-prompt-tokens]")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
