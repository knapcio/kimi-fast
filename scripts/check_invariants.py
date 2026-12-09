#!/usr/bin/env python3
"""Tier-2 cluster invariant & golden regression suite for kimi-fast (target <= 5 min).

Python 3 standard library only (zero external dependencies).

Checks:
  1. Invariant 1 — Draft ON vs Draft OFF:
     100% identical outputs and completion-token counts across 20 deterministic prompts
     (T=0, max_tokens=64, seed=42). Provide --no-draft-url <URL> or --restart-no-draft-cmd <CMD>
     (and optional --restart-draft-on-cmd <CMD>) to run both arms; otherwise marked SKIP (or FAIL
     with --require-draft-off). The arms must be distinct: the server-reported draft counters
     (`usage.step_stats.draft_tokens`, or `usage.speculative.drafted`) must be positive in the ON arm
     and zero on every OFF-arm request, and --no-draft-url equal to --url without a restart hook
     FAILS. --allow-self-compare runs such a self-comparison as a smoke test, reported NOT RUN.
  2. Invariant 2 — C=1 vs C=4:
     4 concurrent deterministic prompts at C=4 must match C=1 outputs 100% identically.
  3. Invariant 3 — Prefix Cache Hit vs Cold Scratch (8K & 32K):
     Fresh cold prompt (cached_tokens == 0) vs warm cached repeat must produce 100% identical
     outputs at both ~8K and ~32K context. The warm hit must be a positive whole number of 256-token
     cache blocks that leaves at least the final prompt token to compute:
     0 < cached_tokens <= 256 * floor((prompt_tokens - 1) / 256), cached_tokens % 256 == 0.
  4. Invariant 4 — Repeatability:
     2 consecutive runs of the same prompts produce 100% identical outputs.
  5. Golden Baseline (tests/golden_20.json):
     All 20 deterministic prompts match saved golden SHA256 & exact text.
     Use --record ONLY after Tier-3 pre-release gate passes to create/refresh goldens.
  6. Quick Speed Guard:
     Median ms/step and tok/step across 6 prompts within +/-2% threshold of saved
     baseline in tests/golden_20.json.

Every request must stream a complete, non-empty completion: an in-stream error frame, a stream that
ends without `data: [DONE]` or without a terminal finish_reason, or an empty completion fails the check
that issued it (row 0 covers the shared C=1 sweep). An engine that fails every request therefore cannot
pass by producing identical empty outputs on every arm.

Prints a clean Markdown PASS/FAIL summary table ready to paste into a GitHub PR, followed by a warning
that names every SKIPPED or NOT RUN check and why. A NOT RUN check makes the result non-PASS (exit 3). `--self-test` runs an offline test of the stream parser and the
summary against canned streams and a local fake server.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Deterministic 20-prompt suite (T=0, max_tokens=64, seed=42)
# ---------------------------------------------------------------------------

def _build_medium_context_prompt() -> str:
    """Deterministic ~2K-token context with an embedded factual needle."""
    blocks = []
    for i in range(1, 51):
        blocks.append(
            f"[Section {i:02d}] Subsystem node-{i:02d} operates on ring {i % 6} with "
            f"nominal buffer depth {64 + (i * 17) % 128} slots and checksum tag "
            f"K3-{i * 31:04d}. Scheduled maintenance windows rotate every {(i % 7) + 2} days "
            f"without dropping active sessions or altering committed checkpoint epochs."
        )
    blocks[27] += (
        " CRITICAL AUDIT RECORD: Calibration key ALPHA-7492-ZETA was ratified on "
        "cycle 418 with tolerance 0.0025."
    )
    body = "\n".join(blocks)
    return (
        "Read the technical log below carefully.\n\n"
        f"{body}\n\n"
        "Question: What is the exact calibration key, cycle number, and tolerance "
        "stated in the CRITICAL AUDIT RECORD? Reply concisely."
    )


def _build_long_context_prompt(target_tokens: int, nonce: str) -> str:
    """Build a deterministic ~target_tokens prompt (~3.6 chars/token) with a unique cold nonce."""
    sample_line = (
        "Entry 00000: telemetry_group=G0 latency_us=100 throughput_gbps=180.0 "
        "queue_depth=4 status=NOMINAL digest=blk_00000000 epoch=0 rail=0 parity=OK.\n"
    )
    # Kimi tokenizer averages ~3.61 chars/token on structured ASCII telemetry
    chars_per_tok = 3.6
    n_lines = max(32, int((target_tokens * chars_per_tok) / len(sample_line)))
    needle_idx = (n_lines * 3) // 5
    lines = [
        f"Session-Nonce: {nonce}",
        f"Archive-Scope: Long-context exactness verification (~{target_tokens} tokens).",
    ]
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"Entry {i:05d}: telemetry_group=G{(i % 8)} latency_us={100 + (i % 50)} "
                f"VERIFICATION_TOKEN=DELTA-{target_tokens}-{(i * 7) % 997:03d} "
                f"status=NOMINAL note=exact_bf16_kv_audit_marker_record."
            )
        else:
            lines.append(
                f"Entry {i:05d}: telemetry_group=G{(i % 8)} latency_us={100 + (i % 50)} "
                f"throughput_gbps={180 + (i % 19)}.{(i * 3) % 10} "
                f"queue_depth={4 + (i % 12)} status=NOMINAL "
                f"digest=blk_{(i * 2654435761) & 0xFFFFFFFF:08x} "
                f"epoch={i // 16} rail={i % 2} parity=OK."
            )
    lines.append(
        "\nQuestion: Quote the exact VERIFICATION_TOKEN value from the log above "
        "and state its Entry number. Reply in one short sentence."
    )
    return "\n".join(lines)


PROMPTS_20: List[Dict[str, Any]] = [
    # Prose (3)
    {
        "id": "p01_prose_arch",
        "category": "prose",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Explain in three concise sentences why paged KV caches reduce memory fragmentation during LLM serving."}
        ],
    },
    {
        "id": "p02_prose_summary",
        "category": "prose",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Summarize the key difference between tensor parallelism and expert parallelism in a Mixture-of-Experts model in 3 bullet points."}
        ],
    },
    {
        "id": "p03_prose_spec",
        "category": "prose",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Describe how speculative decoding preserves the exact target output distribution while reducing decode latency."}
        ],
    },
    # Code (4)
    {
        "id": "p04_code_python",
        "category": "code",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Write a pure Python function `merge_intervals(intervals)` that merges overlapping [start, end] integer intervals. Code only."}
        ],
    },
    {
        "id": "p05_code_c",
        "category": "code",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Write a C17 function `uint32_t next_pow2(uint32_t v)` that returns the smallest power of two >= v (returning 1 for v=0). Code only."}
        ],
    },
    {
        "id": "p06_code_sql",
        "category": "code",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Write a standard SQL query to return the top 3 departments by average salary from table `employees(id, dept, salary)` where count(*) >= 5."}
        ],
    },
    {
        "id": "p07_code_rust",
        "category": "code",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Write a Rust function `fn dedup_preserve_order<T: Eq + std::hash::Hash + Clone>(xs: &[T]) -> Vec<T>`. Code only."}
        ],
    },
    # Strict JSON / Structured (3)
    {
        "id": "p08_json_schema",
        "category": "json",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": 'Return ONLY valid minified JSON with keys "status" ("ok"), "nodes" (6), and "rails" (["rail0","rail1"]). No markdown fences.'}
        ],
    },
    {
        "id": "p09_json_extract",
        "category": "json",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": 'Extract name, year, and role from "Ada Lovelace published notes on the Analytical Engine in 1843 as a mathematician." Return ONLY valid JSON.'}
        ],
    },
    {
        "id": "p10_structured_csv",
        "category": "json",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Output a 4-row CSV (header + 3 rows) with columns `rank,role,port` for ranks 0, 1, 2 where rank 0 is leader on port 8199 and followers use port 0."}
        ],
    },
    # Arithmetic / Math / Logic (3)
    {
        "id": "p11_math_arith",
        "category": "math",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Compute (17 * 23) + (144 / 12) - 5^2 step by step and give the final integer."}
        ],
    },
    {
        "id": "p12_math_prob",
        "category": "math",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "A fair six-sided die is rolled twice. What is the exact simplified fraction probability that the sum is 9?"}
        ],
    },
    {
        "id": "p13_math_binary",
        "category": "math",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Convert decimal 2026 to binary and hexadecimal. Show both values clearly."}
        ],
    },
    # Multilingual (3)
    {
        "id": "p14_lang_polish",
        "category": "multilingual",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Wyjasnij krotko w dwoch zdaniach po polsku, czym jest deterministyczne probkowanie przy temperaturze T=0."}
        ],
    },
    {
        "id": "p15_lang_japanese",
        "category": "multilingual",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "量子化とは何か、日本語で2文以内で簡潔に説明してください。"}
        ],
    },
    {
        "id": "p16_lang_spanish",
        "category": "multilingual",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": "Explica brevemente en dos frases en espanol por que la cache de prefijos acelera las solicitudes repetidas."}
        ],
    },
    # Thinking ON (2)
    {
        "id": "p17_think_logic",
        "category": "thinking",
        "enable_thinking": True,
        "messages": [
            {"role": "user", "content": "If 3 machines make 3 widgets in 3 minutes, how many minutes does it take 100 machines to make 100 widgets? Answer concisely."}
        ],
    },
    {
        "id": "p18_think_code_bug",
        "category": "thinking",
        "enable_thinking": True,
        "messages": [
            {"role": "user", "content": "What is the subtle bug in `int mid = (lo + hi) / 2;` in C++ binary search, and what is the safe alternative?"}
        ],
    },
    # Tool / Agentic structured prompt (1)
    {
        "id": "p19_tool_plan",
        "category": "agentic",
        "enable_thinking": False,
        "messages": [
            {
                "role": "system",
                "content": "You are a cluster diagnostic assistant. Always answer with a compact numbered checklist of at most 3 steps.",
            },
            {
                "role": "user",
                "content": "An RDMA link reports high pause-frame counters on rail 1. List the first 3 read-only diagnostic commands to run.",
            },
        ],
    },
    # Medium ~2K context needle (1)
    {
        "id": "p20_medium_ctx",
        "category": "context",
        "enable_thinking": False,
        "messages": [
            {"role": "user", "content": _build_medium_context_prompt()}
        ],
    },
]

# 4 diverse prompts executed concurrently for Invariant 2 (C=1 vs C=4)
C4_PROMPT_IDS = [
    "p01_prose_arch",
    "p04_code_python",
    "p08_json_schema",
    "p11_math_arith",
]

# 2 prompts executed back-to-back for Invariant 4 (Repeatability)
REPEAT_PROMPT_IDS = [
    "p02_prose_summary",
    "p17_think_logic",
]

# 6 diverse prompts for Quick Speed Guard (ms/step & tok/step, max_tokens=128)
SPEED_GUARD_IDS = [
    "p01_prose_arch",
    "p04_code_python",
    "p07_code_rust",
    "p11_math_arith",
    "p17_think_logic",
    "p19_tool_plan",
]


# The radix prefix cache restores whole blocks of this many tokens (sched_v7 SCHED_PAGE_TOKENS) and never the
# final prompt token, which always runs to produce the first logit (prefix_cache_lookup_and_pin).
PREFIX_BLOCK_TOKENS = 256

EXIT_NOT_RUN = 3


# ---------------------------------------------------------------------------
# HTTP / SSE client (stdlib only)
# ---------------------------------------------------------------------------

@dataclass
class CompletionResult:
    prompt_id: str
    content: str
    reasoning_content: str
    tool_calls_json: str
    sha256: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    steps: int
    draft_tokens: int
    accepted_tokens: int
    ttft_s: float
    decode_s: float
    total_s: float
    ms_per_step: Optional[float]
    tok_per_step: Optional[float]


def _canonical_sha256(reasoning: str, content: str, tool_calls_json: str) -> str:
    payload = reasoning + content
    if tool_calls_json:
        payload += "\n__TOOL_CALLS__\n" + tool_calls_json
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_health(base_url: str, timeout: float = 10.0) -> Tuple[bool, str]:
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            return (resp.status == 200, f"HTTP {resp.status} {body[:120]}")
    except Exception as exc:
        return (False, str(exc))


def wait_for_health(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        ok, info = check_health(base_url, timeout=5.0)
        if ok:
            return
        last_err = info
        time.sleep(2.0)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s: {last_err}")


def discover_model(base_url: str, explicit_model: Optional[str], timeout: float = 15.0) -> str:
    if explicit_model:
        return explicit_model
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}: {data}")
    return str(models[0]["id"])


class StreamError(RuntimeError):
    """A streamed completion that must not be compared: in-stream error, truncated or empty."""


# Raised by one request; the check that issued it reports FAIL with the message instead of aborting the suite.
REQUEST_ERRORS = (StreamError, OSError, ValueError, RuntimeError)


@dataclass
class ParsedStream:
    reasoning: str
    content: str
    tool_calls_json: str
    finish_reason: str
    usage: Dict[str, Any]
    t_first_tok: Optional[float]
    t_last_tok: Optional[float]


def parse_sse_stream(lines: Iterable[Any], prompt_id: str) -> ParsedStream:
    """Parse an OpenAI chat-completions SSE stream (bytes or str lines).

    Raises StreamError on an in-stream error frame, a malformed frame, a stream that ends without
    `data: [DONE]`, a missing terminal `finish_reason`, or a completion with no text and no tool calls:
    an engine that fails every request must not produce matching (empty) hashes on every arm.
    """
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    finish_reason = ""
    usage: Dict[str, Any] = {}
    saw_done = False
    t_first_tok: Optional[float] = None
    t_last_tok: Optional[float] = None

    for raw_line in lines:
        if isinstance(raw_line, bytes):
            raw_line = raw_line.decode("utf-8", errors="replace")
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            saw_done = True
            break
        try:
            chunk = json.loads(data_str)
        except ValueError as exc:
            raise StreamError(f"STREAM_BAD_FRAME `{prompt_id}`: {exc}: {data_str[:200]}") from None
        if not isinstance(chunk, dict):
            raise StreamError(f"STREAM_BAD_FRAME `{prompt_id}`: not a JSON object: {data_str[:200]}")
        if "error" in chunk:
            err = chunk["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise StreamError(f"STREAM_ERROR_FRAME `{prompt_id}`: server reported an error mid-stream: {msg}")
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        ch0 = choices[0]
        if ch0.get("finish_reason"):
            finish_reason = str(ch0["finish_reason"])
        delta = ch0.get("delta") or {}
        emitted_any = False

        rc = delta.get("reasoning_content")
        if isinstance(rc, str) and rc:
            reasoning_parts.append(rc)
            emitted_any = True

        ct = delta.get("content")
        if isinstance(ct, str) and ct:
            content_parts.append(ct)
            emitted_any = True

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            emitted_any = True
            for tc in tcs:
                idx = int(tc.get("index", 0))
                acc = tool_calls_by_idx.setdefault(
                    idx,
                    {"type": tc.get("type", "function"), "function": {"name": "", "arguments": ""}},
                )
                fn = tc.get("function") or {}
                if fn.get("name"):
                    acc["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    acc["function"]["arguments"] += str(fn["arguments"])

        if emitted_any:
            now = time.monotonic()
            if t_first_tok is None:
                t_first_tok = now
            t_last_tok = now

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    tool_calls_list = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    tool_calls_json = (
        json.dumps(tool_calls_list, sort_keys=True, separators=(",", ":"))
        if tool_calls_list
        else ""
    )

    if not saw_done:
        raise StreamError(f"STREAM_TRUNCATED `{prompt_id}`: stream ended without `data: [DONE]`")
    if not finish_reason:
        raise StreamError(f"STREAM_NO_FINISH_REASON `{prompt_id}`: no choice carried a terminal finish_reason")
    if not (reasoning or content or tool_calls_json):
        raise StreamError(
            f"STREAM_EMPTY `{prompt_id}`: empty completion (finish_reason={finish_reason}, "
            f"completion_tokens={usage.get('completion_tokens')})"
        )
    return ParsedStream(
        reasoning=reasoning,
        content=content,
        tool_calls_json=tool_calls_json,
        finish_reason=finish_reason,
        usage=usage,
        t_first_tok=t_first_tok,
        t_last_tok=t_last_tok,
    )


def run_chat_stream(
    base_url: str,
    model: str,
    prompt_id: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    seed: int = 42,
    enable_thinking: Optional[bool] = None,
    timeout: float = 300.0,
) -> CompletionResult:
    """Call /v1/chat/completions with stream=True, temperature=0.0, and include_usage=True."""
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    url = base_url.rstrip("/") + "/v1/chat/completions"
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} on {prompt_id}: {err_body[:400]}")
        parsed = parse_sse_stream(resp, prompt_id)

    t_end = time.monotonic()
    t_first_tok = parsed.t_first_tok
    t_last_tok = parsed.t_last_tok
    total_s = t_end - t_start
    ttft_s = (t_first_tok - t_start) if t_first_tok is not None else total_s
    decode_s = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None) else 0.0

    reasoning = parsed.reasoning
    content = parsed.content
    tool_calls_json = parsed.tool_calls_json
    finish_reason = parsed.finish_reason
    usage = parsed.usage

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(ptd.get("cached_tokens") or 0)
    # The server omits both objects when the request ran no speculative step, so absence means zero drafts.
    step_stats = usage.get("step_stats") or {}
    speculative = usage.get("speculative") or {}
    steps = int(step_stats.get("steps") or 0)
    draft_tokens = max(int(step_stats.get("draft_tokens") or 0), int(speculative.get("drafted") or 0))
    accepted_tokens = max(int(step_stats.get("accepted_tokens") or 0), int(speculative.get("accepted") or 0))

    decode_tokens = max(completion_tokens - 1, 0)
    ms_per_step: Optional[float] = None
    tok_per_step: Optional[float] = None
    if steps > 0 and decode_s > 0.0:
        ms_per_step = (decode_s * 1000.0) / float(steps)
        tok_per_step = float(decode_tokens) / float(steps)

    return CompletionResult(
        prompt_id=prompt_id,
        content=content,
        reasoning_content=reasoning,
        tool_calls_json=tool_calls_json,
        sha256=_canonical_sha256(reasoning, content, tool_calls_json),
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        steps=steps,
        draft_tokens=draft_tokens,
        accepted_tokens=accepted_tokens,
        ttft_s=ttft_s,
        decode_s=decode_s,
        total_s=total_s,
        ms_per_step=ms_per_step,
        tok_per_step=tok_per_step,
    )


# ---------------------------------------------------------------------------
# Comparison & diff formatting
# ---------------------------------------------------------------------------

def _diff_snippet(label_a: str, text_a: str, label_b: str, text_b: str, max_lines: int = 12) -> str:
    lines = list(
        difflib.unified_diff(
            text_a.splitlines(),
            text_b.splitlines(),
            fromfile=label_a,
            tofile=label_b,
            lineterm="",
            n=2,
        )
    )
    if not lines:
        return f"  ({label_a!r} vs {label_b!r}: whitespace/encoding diff)"
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"  ... (+{len(lines) - max_lines} diff lines)"]
    return "\n".join("  " + ln for ln in lines)


def compare_pair(
    label_a: str,
    res_a: Dict[str, Any],
    label_b: str,
    res_b: Dict[str, Any],
) -> Optional[str]:
    """Compare two completion records (dict or CompletionResult-as-dict). Returns error string or None."""
    sha_a, sha_b = res_a["sha256"], res_b["sha256"]
    c_a, c_b = res_a["content"], res_b["content"]
    r_a, r_b = res_a["reasoning_content"], res_b["reasoning_content"]
    t_a, t_b = res_a.get("tool_calls_json", ""), res_b.get("tool_calls_json", "")
    if sha_a == sha_b and c_a == c_b and r_a == r_b and t_a == t_b:
        return None
    pid = res_a.get("prompt_id", "unknown")
    parts = [
        f"MISMATCH on `{pid}`: {label_a} sha={sha_a[:12]} (tok={res_a.get('completion_tokens')}) "
        f"!= {label_b} sha={sha_b[:12]} (tok={res_b.get('completion_tokens')})"
    ]
    if r_a != r_b:
        parts.append("  [reasoning_content diff]")
        parts.append(_diff_snippet(label_a, r_a, label_b, r_b))
    if c_a != c_b:
        parts.append("  [content diff]")
        parts.append(_diff_snippet(label_a, c_a, label_b, c_b))
    if t_a != t_b:
        parts.append("  [tool_calls diff]")
        parts.append(_diff_snippet(label_a, t_a, label_b, t_b))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------

def try_chat_stream(*args: Any, **kwargs: Any) -> Tuple[Optional[CompletionResult], str]:
    """run_chat_stream that returns (None, message) instead of raising for a failed request."""
    prompt_id = kwargs.get("prompt_id", args[2] if len(args) > 2 else "unknown")
    try:
        return run_chat_stream(*args, **kwargs), ""
    except StreamError as exc:
        return None, str(exc)
    except REQUEST_ERRORS as exc:
        return None, f"REQUEST_FAILED `{prompt_id}`: {type(exc).__name__}: {exc}"


def run_suite_sequential(
    base_url: str,
    model: str,
    prompts: Sequence[Dict[str, Any]],
    max_tokens: int,
    seed: int,
    timeout: float,
) -> Tuple[Dict[str, CompletionResult], Dict[str, str]]:
    """Returns (results, errors), both keyed by prompt id; a prompt is in exactly one of them."""
    out: Dict[str, CompletionResult] = {}
    errors: Dict[str, str] = {}
    for p in prompts:
        res, err = try_chat_stream(
            base_url=base_url,
            model=model,
            prompt_id=p["id"],
            messages=p["messages"],
            max_tokens=max_tokens,
            seed=seed,
            enable_thinking=p.get("enable_thinking"),
            timeout=timeout,
        )
        if res is None:
            errors[p["id"]] = err
        else:
            out[p["id"]] = res
    return out, errors


def run_suite_concurrent(
    base_url: str,
    model: str,
    prompts: Sequence[Dict[str, Any]],
    max_tokens: int,
    seed: int,
    timeout: float,
    workers: int = 4,
) -> Tuple[Dict[str, CompletionResult], Dict[str, str]]:
    """Returns (results, errors), both keyed by prompt id; a prompt is in exactly one of them."""
    out: Dict[str, CompletionResult] = {}
    errors: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                try_chat_stream,
                base_url,
                model,
                p["id"],
                p["messages"],
                max_tokens,
                seed,
                p.get("enable_thinking"),
                timeout,
            ): p["id"]
            for p in prompts
        }
        for fut in concurrent.futures.as_completed(futs):
            pid = futs[fut]
            res, err = fut.result()
            if res is None:
                errors[pid] = err
            else:
                out[pid] = res
    return out, errors


def compare_arms(
    pids: Sequence[str],
    label_a: str,
    results_a: Dict[str, Any],
    label_b: str,
    results_b: Dict[str, Any],
) -> Tuple[int, List[str]]:
    """Compares results_a[pid] with results_b[pid] (CompletionResult or golden record dict).

    Returns (identical count, error strings). A prompt missing on either side (its request failed) is never
    counted as identical.
    """
    identical = 0
    errs: List[str] = []
    for pid in pids:
        ra, rb = results_a.get(pid), results_b.get(pid)
        if ra is None or rb is None:
            missing = label_a if ra is None else label_b
            errs.append(f"NOT_COMPARED `{pid}`: no {missing} result (its request failed or it is not recorded)")
            continue
        da = ra if isinstance(ra, dict) else asdict(ra)
        db = rb if isinstance(rb, dict) else asdict(rb)
        err = compare_pair(label_a, da, label_b, db)
        if err:
            errs.append(err)
        else:
            identical += 1
    return identical, errs


def normalize_url(url: str) -> str:
    """scheme://host:port/path with loopback aliases folded, so two spellings of one server compare equal."""
    parts = urllib.parse.urlsplit(url.strip())
    scheme = (parts.scheme or "http").lower()
    host = (parts.hostname or "").lower()
    if host in ("localhost", "::1", "0.0.0.0", "127.0.0.1"):
        host = "127.0.0.1"
    port = parts.port or (443 if scheme == "https" else 80)
    return f"{scheme}://{host}:{port}{parts.path.rstrip('/')}"


def check_draft_arms(
    pids: Sequence[str],
    on_results: Dict[str, CompletionResult],
    off_results: Dict[str, CompletionResult],
) -> Tuple[List[str], str]:
    """The ON arm must have drafted and the OFF arm must not have: server-reported draft counters, per request.

    Also requires equal completion-token counts per prompt (identical text from different token IDs differs here).
    Returns (errors, summary note).
    """
    errs: List[str] = []
    on_drafts = sum(on_results[p].draft_tokens for p in pids if p in on_results)
    on_drafting = sum(1 for p in pids if p in on_results and on_results[p].draft_tokens > 0)
    if on_drafts <= 0:
        errs.append(
            "DRAFT_ON_ARM_DID_NOT_DRAFT: the Draft ON arm reported 0 draft tokens over "
            f"{sum(1 for p in pids if p in on_results)} requests (usage.step_stats / usage.speculative), "
            "so the comparison does not exercise speculative decoding"
        )
    off_drafting = [p for p in pids if p in off_results and off_results[p].draft_tokens > 0]
    for p in off_drafting:
        errs.append(f"DRAFT_OFF_ARM_DRAFTED `{p}`: the Draft OFF arm reported {off_results[p].draft_tokens} draft tokens")
    for p in pids:
        a, b = on_results.get(p), off_results.get(p)
        if a is not None and b is not None and a.completion_tokens != b.completion_tokens:
            errs.append(
                f"TOKEN_COUNT_MISMATCH `{p}`: Draft_ON completion_tokens={a.completion_tokens} "
                f"!= Draft_OFF completion_tokens={b.completion_tokens}"
            )
    note = (f"ON arm drafted {on_drafts} tokens on {on_drafting}/{len(pids)} prompts; "
            f"OFF arm drafted on {len(off_drafting)}/{len(pids)}")
    return errs, note


def check_prefix_hit(tag: str, cold: CompletionResult, warm: CompletionResult) -> List[str]:
    """A warm repeat restores a positive whole number of cache blocks and never the final prompt token.

    The exact hit length also depends on which block boundaries hold a KDA checkpoint (prefill chunk ends, checkpoint
    thinning under pool pressure), so only the block granularity and the upper bound are required.
    """
    errs: List[str] = []
    if cold.cached_tokens != 0:
        errs.append(f"PREFIX_COLD_NOT_FRESH `{tag}`: expected cached_tokens==0 on fresh nonce, got {cold.cached_tokens}")
    if warm.prompt_tokens != cold.prompt_tokens or warm.prompt_tokens <= 0:
        errs.append(f"PREFIX_PROMPT_MISMATCH `{tag}`: cold prompt_tokens={cold.prompt_tokens}, "
                    f"warm prompt_tokens={warm.prompt_tokens}")
    hit = warm.cached_tokens
    max_hit = PREFIX_BLOCK_TOKENS * ((warm.prompt_tokens - 1) // PREFIX_BLOCK_TOKENS) if warm.prompt_tokens > 0 else 0
    if hit <= 0:
        errs.append(f"PREFIX_WARM_NO_HIT `{tag}`: expected cached_tokens>0 on repeat, got {hit}")
    elif hit % PREFIX_BLOCK_TOKENS != 0:
        errs.append(f"PREFIX_HIT_NOT_BLOCK_ALIGNED `{tag}`: cached_tokens={hit} is not a multiple of "
                    f"{PREFIX_BLOCK_TOKENS}")
    elif hit > max_hit:
        errs.append(f"PREFIX_HIT_TOO_LONG `{tag}`: cached_tokens={hit} exceeds {max_hit} "
                    f"(whole blocks before the final token of a {warm.prompt_tokens}-token prompt)")
    return errs


def serialize_golden_record(r: CompletionResult) -> Dict[str, Any]:
    return {
        "prompt_id": r.prompt_id,
        "completion_tokens": r.completion_tokens,
        "content": r.content,
        "reasoning_content": r.reasoning_content,
        "tool_calls_json": r.tool_calls_json,
        "sha256": r.sha256,
        "finish_reason": r.finish_reason,
    }


def _print_markdown_summary(rows: List[Tuple[str, str, str]], elapsed_s: float) -> str:
    lines = [
        "### Tier-2 Invariant & Regression Summary (`make check`)",
        "",
        "| Check | Status | Details |",
        "| --- | :---: | --- |",
    ]
    for name, status, details in rows:
        lines.append(f"| {name} | **{status}** | {details} |")
    lines.append("")
    skipped = [(name, details) for name, status, details in rows if status == "SKIP"]
    not_run = [(name, details) for name, status, details in rows if status == "NOT RUN"]
    failed = [name for name, status, _ in rows if status == "FAIL"]
    if skipped:
        lines.append(
            f"> **WARNING: {len(skipped)} of {len(rows)} checks were SKIPPED and verified nothing. "
            "The result below does not cover them:**"
        )
        for name, details in skipped:
            lines.append(f"> - **{name}**: {details}")
        lines.append("")
    if not_run:
        lines.append(f"> **{len(not_run)} of {len(rows)} checks were NOT RUN as specified, so the result is not PASS:**")
        for name, details in not_run:
            lines.append(f"> - **{name}**: {details}")
        lines.append("")
    if failed:
        verdict = f"FAIL ({len(failed)} failed: {', '.join(failed)})"
    elif not_run:
        verdict = f"NOT PASS ({len(not_run)} NOT RUN: {', '.join(name for name, _ in not_run)})"
    elif skipped:
        verdict = f"PASS with {len(skipped)} SKIPPED (see the warning above)"
    else:
        verdict = "PASS (all checks ran)"
    lines.append(f"**Result: {verdict}**")
    lines.append("")
    lines.append(f"_Total wall time: `{elapsed_s:.1f}s`_")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline self-test (--self-test): canned SSE streams and a local fake server
# ---------------------------------------------------------------------------

def _sse(*frames: Any) -> List[bytes]:
    out = []
    for f in frames:
        data = f if isinstance(f, str) else json.dumps(f)
        out.append(f"data: {data}\n".encode("utf-8"))
        out.append(b"\n")
    return out


def _delta(**kw: Any) -> Dict[str, Any]:
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": kw, "finish_reason": None}]}


def _finish(reason: str = "stop") -> Dict[str, Any]:
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def _usage(completion_tokens: int, cached: int = 0, prompt_tokens: int = 10, drafts: int = 0) -> Dict[str, Any]:
    usage: Dict[str, Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if cached:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    if drafts:
        # Like the server: both counter objects appear only for requests that ran speculative steps.
        steps = max(completion_tokens - 1, 1)
        usage["step_stats"] = {"steps": steps, "draft_tokens": drafts, "accepted_tokens": min(drafts, steps)}
        usage["speculative"] = {"steps": steps, "drafted": drafts, "accepted": min(drafts, steps)}
    return {"object": "chat.completion.chunk", "choices": [], "usage": usage}


@dataclass
class FakeServerCfg:
    """Behaviour of one fake server. error: every completion ends in an in-stream error frame. drafts: draft tokens
    reported per request (0 = the counters are omitted, as for a server that does not draft). cached: "blocks" reports
    whole 256-token blocks short of the final prompt token on a repeat, "bad8" reports 8, "over" whole blocks that
    include the final prompt token."""
    error: bool = False
    drafts: int = 0
    cached: str = "blocks"


def _fake_cached_tokens(cfg: FakeServerCfg, prompt_tokens: int) -> int:
    if cfg.cached == "bad8":
        return 8
    if cfg.cached == "over":
        return PREFIX_BLOCK_TOKENS * ((prompt_tokens + PREFIX_BLOCK_TOKENS - 1) // PREFIX_BLOCK_TOKENS)
    return PREFIX_BLOCK_TOKENS * ((prompt_tokens - 1) // PREFIX_BLOCK_TOKENS)


def _start_fake_server(cfg: FakeServerCfg) -> Any:
    """Starts a local stdlib HTTP server with deterministic answers; returns the server (url via server_address)."""
    import http.server
    import threading

    seen: set = set()
    seen_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, "text/plain", b"ok")
            elif self.path == "/v1/models":
                self._send(200, "application/json", json.dumps({"data": [{"id": "fake"}]}).encode())
            else:
                self._send(404, "text/plain", b"")

        def do_POST(self) -> None:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            key = json.dumps(req["messages"], sort_keys=True)
            if cfg.error:
                frames = _sse({"error": {"message": "engine step failed", "type": "server_error"}}, "[DONE]")
            else:
                prompt_tokens = max(1, len(key) // 4)
                with seen_lock:
                    cached = _fake_cached_tokens(cfg, prompt_tokens) if key in seen else 0
                    seen.add(key)
                text = "answer-" + hashlib.sha256(key.encode()).hexdigest()[:8]
                frames = _sse(_delta(content=text[:4]), _delta(content=text[4:]), _finish("stop"),
                              _usage(2, cached, prompt_tokens, cfg.drafts), "[DONE]")
            self._send(200, "text/event-stream", b"".join(frames))

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run_fake_suite(on: FakeServerCfg, extra_args: Sequence[str], off: Optional[FakeServerCfg] = None,
                    same_server_off: bool = False) -> Tuple[int, str]:
    """Runs main() against fake servers: `on` serves --url; `off` (when given) serves --no-draft-url, and
    same_server_off passes --url again as --no-draft-url. Returns (exit code, Markdown summary + output)."""
    import contextlib
    import io
    import tempfile

    servers = [_start_fake_server(on)]
    url = f"http://127.0.0.1:{servers[0].server_address[1]}"
    args = list(extra_args)
    if off is not None:
        servers.append(_start_fake_server(off))
        args += ["--no-draft-url", f"http://localhost:{servers[1].server_address[1]}/"]
    elif same_server_off:
        args += ["--no-draft-url", url.replace("127.0.0.1", "localhost") + "/"]
    try:
        with tempfile.TemporaryDirectory() as td:
            md_path = os.path.join(td, "summary.md")
            argv = ["--url", url, "--golden", os.path.join(td, "missing.json"),
                    "--out-md", md_path, "--timeout", "10", *args]
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                rc = main(argv)
            md = Path(md_path).read_text(encoding="utf-8") if os.path.exists(md_path) else ""
            return rc, md + "\n" + sink.getvalue()
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


def _row_status(out: str, row: str) -> str:
    for ln in out.splitlines():
        if ln.startswith(f"| {row}"):
            cells = [c.strip() for c in ln.split("|")]
            return cells[2].strip("*") if len(cells) > 2 else ""
    return ""


def _self_test_draft_arms(expect: Any) -> None:
    """Invariant 1 must PASS only for distinct arms that drafted (ON) and did not (OFF)."""
    inv1 = "1. Invariant: Draft ON vs Draft OFF"
    base = ["--skip-speed", "--skip-longctx"]
    rc, out = _run_fake_suite(FakeServerCfg(drafts=5), base, off=FakeServerCfg(drafts=0))
    expect("distinct arms, ON drafted, OFF did not: Invariant 1 PASS", rc == 0 and _row_status(out, inv1) == "PASS",
           f"rc={rc}\n{out}")
    rc, out = _run_fake_suite(FakeServerCfg(drafts=5), base, same_server_off=True)
    expect("--no-draft-url naming the ON server: Invariant 1 FAIL", rc == 1 and _row_status(out, inv1) == "FAIL"
           and "INVARIANT_1_SAME_SERVER" in out, f"rc={rc}\n{out}")
    rc, out = _run_fake_suite(FakeServerCfg(drafts=5), base + ["--allow-self-compare"], same_server_off=True)
    expect("self-comparison opt-out: Invariant 1 NOT RUN, result not PASS",
           rc == EXIT_NOT_RUN and _row_status(out, inv1) == "NOT RUN" and "Result: NOT PASS" in out, f"rc={rc}\n{out}")
    rc, out = _run_fake_suite(FakeServerCfg(drafts=0), base, off=FakeServerCfg(drafts=0))
    expect("ON arm with zero drafts: Invariant 1 FAIL", rc == 1 and _row_status(out, inv1) == "FAIL"
           and "DRAFT_ON_ARM_DID_NOT_DRAFT" in out, f"rc={rc}\n{out}")
    rc, out = _run_fake_suite(FakeServerCfg(drafts=5), base, off=FakeServerCfg(drafts=5))
    expect("OFF arm that drafted: Invariant 1 FAIL", rc == 1 and _row_status(out, inv1) == "FAIL"
           and "DRAFT_OFF_ARM_DRAFTED" in out, f"rc={rc}\n{out}")


def _self_test_prefix_hits(expect: Any) -> None:
    """Invariant 3 must reject hit lengths the block cache cannot produce."""
    pfx = "3. Invariant: Prefix Cache"
    for cached, code in (("bad8", "PREFIX_HIT_NOT_BLOCK_ALIGNED"), ("over", "PREFIX_HIT_TOO_LONG")):
        rc, out = _run_fake_suite(FakeServerCfg(cached=cached), ["--skip-speed"])
        expect(f"prefix hit '{cached}': Invariant 3 FAIL ({code})",
               rc == 1 and _row_status(out, pfx) == "FAIL" and code in out, f"rc={rc}\n{out}")


def run_self_test() -> int:
    failures: List[str] = []

    def expect(name: str, cond: bool, info: str = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {info}" if info and not cond else ""))
        if not cond:
            failures.append(name)

    def parse_err(lines: Iterable[Any]) -> str:
        try:
            parse_sse_stream(lines, "t")
        except StreamError as exc:
            return str(exc)
        return ""

    usage = _usage(3)
    ok = parse_sse_stream(_sse(_delta(reasoning_content="think "), _delta(content="Hel"), _delta(content="lo"),
                               _finish("length"), usage, "[DONE]"), "t")
    expect("normal stream parses", ok.content == "Hello" and ok.reasoning == "think " and ok.finish_reason == "length"
           and ok.usage.get("completion_tokens") == 3, repr(ok))
    as_str = [ln.decode() for ln in _sse(_delta(content="x"), _finish(), "[DONE]")]
    expect("str lines accepted", parse_sse_stream(as_str, "t").content == "x")
    tool = parse_sse_stream(_sse(_delta(tool_calls=[{"index": 0, "type": "function",
                                                     "function": {"name": "f", "arguments": "{}"}}]),
                                 _finish("tool_calls"), "[DONE]"), "t")
    expect("tool-call-only stream is not empty", bool(tool.tool_calls_json) and tool.content == "")
    expect("error frame fails", parse_err(_sse(_delta(content="partial"),
                                               {"error": {"message": "boom", "type": "server_error"}},
                                               "[DONE]")).startswith("STREAM_ERROR_FRAME"))
    expect("error frame without choices fails", "boom" in parse_err(_sse({"error": {"message": "boom"}}, "[DONE]")))
    expect("empty completion fails", parse_err(_sse(_finish("stop"), usage, "[DONE]")).startswith("STREAM_EMPTY"))
    expect("missing finish_reason fails",
           parse_err(_sse(_delta(content="abc"), usage, "[DONE]")).startswith("STREAM_NO_FINISH_REASON"))
    expect("missing [DONE] fails", parse_err(_sse(_delta(content="abc"), _finish())).startswith("STREAM_TRUNCATED"))
    expect("malformed frame fails", parse_err(_sse("{not json", "[DONE]")).startswith("STREAM_BAD_FRAME"))

    res = CompletionResult(prompt_id="a", content="x", reasoning_content="", tool_calls_json="",
                           sha256=_canonical_sha256("", "x", ""), finish_reason="stop", prompt_tokens=1,
                           completion_tokens=1, cached_tokens=0, steps=1, draft_tokens=0, accepted_tokens=0,
                           ttft_s=0.0, decode_s=0.0, total_s=0.0, ms_per_step=None, tok_per_step=None)
    same, errs = compare_arms(["a", "b"], "A", {"a": res, "b": res}, "B", {"a": res})
    expect("compare_arms: a failed request is never identical", same == 1 and len(errs) == 1
           and errs[0].startswith("NOT_COMPARED"), repr(errs))

    md = _print_markdown_summary([("1. x", "PASS", "fine"), ("5. y", "SKIP", "no golden")], 1.0)
    expect("summary names SKIPPED checks", "1 of 2 checks were SKIPPED" in md and "**5. y**: no golden" in md
           and "PASS with 1 SKIPPED" in md, md)

    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()):
        rc = main(["--require-golden", "--golden", os.path.join("/nonexistent", uuid.uuid4().hex, "golden.json"),
                   "--url", "http://127.0.0.1:9"])
    expect("--require-golden with a missing file exits non-zero", rc != 0, f"rc={rc}")

    expect("normalize_url folds loopback spellings", normalize_url("http://localhost:8199/") ==
           normalize_url("http://127.0.0.1:8199") != normalize_url("http://127.0.0.1:8200"))

    rc, out = _run_fake_suite(FakeServerCfg(error=True), [])
    expect("engine failing every request in-stream: suite FAILS", rc == 1, f"rc={rc}\n{out}")
    for row in ("0. C=1 sweep", "2. Invariant: C=1 vs C=4", "3. Invariant: Prefix Cache", "4. Invariant: Repeatability",
                "6. Quick Speed Guard"):
        expect(f"  row '{row}' is FAIL", any(ln.startswith(f"| {row}") and "**FAIL**" in ln for ln in out.splitlines()))
    expect("  STREAM_ERROR_FRAME reported", "STREAM_ERROR_FRAME" in out)

    rc, out = _run_fake_suite(FakeServerCfg(), ["--skip-speed"])
    expect("healthy fake engine: suite passes", rc == 0, f"rc={rc}\n{out}")
    expect("  missing golden is reported as SKIPPED", "**5. Golden Baseline (20 prompts)**: golden file" in out
           and "PASS with 3 SKIPPED" in out, out)
    expect("  block-aligned prefix hits pass", _row_status(out, "3. Invariant: Prefix Cache") == "PASS", out)

    _self_test_draft_arms(expect)
    _self_test_prefix_hits(expect)

    print("")
    if failures:
        print(f"[FAIL] check_invariants self-test: {len(failures)} failure(s): {', '.join(failures)}")
        return 1
    print("[PASS] check_invariants self-test")
    return 0


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="kimi-fast Tier-2 cluster invariants, golden baseline & speed guard"
    )
    ap.add_argument("--url", default="http://127.0.0.1:8199", help="Primary (Draft ON) server URL")
    ap.add_argument("--model", default=None, help="Model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--golden", default="tests/golden_20.json", help="Golden baseline JSON path")
    ap.add_argument("--record", action="store_true", help="Record/update golden baseline JSON (use ONLY after Tier 3 passes)")
    ap.add_argument("--verify", action="store_true", help="Verify against golden baseline (default when --record not set)")
    ap.add_argument("--max-tokens", type=int, default=64, help="max_tokens for 20-prompt invariant suite (default: 64)")
    ap.add_argument("--speed-max-tokens", type=int, default=128, help="max_tokens for 6-prompt speed guard (default: 128)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    ap.add_argument("--speed-tol", type=float, default=0.02, help="Speed guard relative tolerance (default: 0.02 = +/-2%%)")
    ap.add_argument("--no-draft-url", default=None, help="Optional Draft OFF server URL for Invariant 1")
    ap.add_argument("--restart-no-draft-cmd", default=None, help="Optional shell hook to restart server with Draft OFF for Invariant 1")
    ap.add_argument("--restart-draft-on-cmd", default=None, help="Optional shell hook to restore Draft ON after Invariant 1")
    ap.add_argument("--require-draft-off", action="store_true", help="Fail if Invariant 1 (Draft OFF) cannot run")
    ap.add_argument("--allow-self-compare", action="store_true",
                    help="Run Invariant 1 although --no-draft-url is the --url server (smoke test only): the check "
                         "is reported NOT RUN and the result is never PASS")
    ap.add_argument("--require-golden", action="store_true", help="Fail if golden file does not exist yet")
    ap.add_argument("--skip-longctx", action="store_true", help="Skip Invariant 3 (8K/32K prefix cache check)")
    ap.add_argument("--skip-speed", action="store_true", help="Skip Check 6 (Quick Speed Guard)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument("--out-md", default=None, help="Optional file path to write the Markdown summary table")
    ap.add_argument("--self-test", action="store_true", help="Run the offline SSE parser / summary self-test and exit (no server)")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    golden_path = Path(args.golden)
    if args.require_golden and not args.record and not golden_path.is_file():
        print(
            f"[ERROR] --require-golden: golden baseline `{args.golden}` not found. Record it with `--record` "
            "after the Tier-3 gate passes, or drop --require-golden to run without it (checks 5 and 6 are then SKIPPED).",
            file=sys.stderr,
        )
        return 1

    t_suite_start = time.monotonic()
    prompt_by_id = {p["id"]: p for p in PROMPTS_20}
    all_pids = [p["id"] for p in PROMPTS_20]
    summary_rows: List[Tuple[str, str, str]] = []
    detailed_errors: List[str] = []
    any_fail = False

    # Preflight health & model discovery
    ok_h, h_info = check_health(args.url)
    if not ok_h:
        print(f"[ERROR] Server health check failed at {args.url}/health: {h_info}", file=sys.stderr)
        return 2
    model = discover_model(args.url, args.model)
    print(f"[INFO] Connected to {args.url} (model={model}, prompts={len(PROMPTS_20)}, max_tokens={args.max_tokens}, T=0, seed={args.seed})")

    # ------------------------------------------------------------------
    # Primary C=1 sweep across all 20 deterministic prompts
    # ------------------------------------------------------------------
    print("[STEP] Running 20 deterministic prompts sequentially (C=1, Draft ON)...")
    c1_results, c1_errors = run_suite_sequential(
        args.url, model, PROMPTS_20, args.max_tokens, args.seed, args.timeout
    )
    sweep_name = "0. C=1 sweep (20 prompts, Draft ON)"
    if c1_errors:
        any_fail = True
        detailed_errors.extend(c1_errors[pid] for pid in all_pids if pid in c1_errors)
        sweep_row = (sweep_name, "FAIL", f"{len(c1_errors)}/{len(PROMPTS_20)} requests failed (error frame, truncated or empty)")
    else:
        sweep_row = (sweep_name, "PASS", f"{len(PROMPTS_20)}/{len(PROMPTS_20)} complete, non-empty streams")

    # ------------------------------------------------------------------
    # Check 2: Invariant 2 — C=1 vs C=4
    # ------------------------------------------------------------------
    print(f"[STEP] Invariant 2: Running C=4 concurrent batch ({len(C4_PROMPT_IDS)} prompts)...")
    c4_prompts = [prompt_by_id[pid] for pid in C4_PROMPT_IDS]
    c4_results, c4_errors = run_suite_concurrent(
        args.url, model, c4_prompts, args.max_tokens, args.seed, args.timeout, workers=4
    )
    c4_same, c4_diffs = compare_arms(C4_PROMPT_IDS, "C=1", c1_results, "C=4", c4_results)
    c4_diffs = [c4_errors[pid] for pid in C4_PROMPT_IDS if pid in c4_errors] + c4_diffs
    if c4_diffs:
        any_fail = True
        detailed_errors.extend(c4_diffs)
        c4_note = f", {len(c4_errors)} C=4 request(s) failed" if c4_errors else ""
        summary_rows.append(("2. Invariant: C=1 vs C=4", "FAIL", f"{c4_same}/{len(C4_PROMPT_IDS)} identical{c4_note}"))
    else:
        summary_rows.append(("2. Invariant: C=1 vs C=4", "PASS", f"{len(C4_PROMPT_IDS)}/{len(C4_PROMPT_IDS)} identical (100% SHA256 match)"))

    # ------------------------------------------------------------------
    # Check 3: Invariant 3 — Prefix Cache Hit vs Cold Scratch (8K & 32K)
    # ------------------------------------------------------------------
    if args.skip_longctx:
        summary_rows.append(("3. Invariant: Prefix Cache vs Cold (8K & 32K)", "SKIP", "skipped via --skip-longctx"))
    else:
        print("[STEP] Invariant 3: Prefix Cache Hit vs Cold Scratch (8K & 32K)...")
        pfx_errors: List[str] = []
        pfx_notes: List[str] = []
        run_nonce = uuid.uuid4().hex[:12]
        for ctx_tok in (8192, 32768):
            tag = f"{ctx_tok // 1024}K"
            long_prompt = _build_long_context_prompt(ctx_tok, f"{run_nonce}-{tag}")
            msgs = [{"role": "user", "content": long_prompt}]
            cold, cold_err = try_chat_stream(
                args.url, model, f"pfx_{tag}_cold", msgs, max_tokens=args.max_tokens,
                seed=args.seed, enable_thinking=False, timeout=max(args.timeout, 300.0)
            )
            warm, warm_err = try_chat_stream(
                args.url, model, f"pfx_{tag}_warm", msgs, max_tokens=args.max_tokens,
                seed=args.seed, enable_thinking=False, timeout=max(args.timeout, 300.0)
            )
            if cold is None or warm is None:
                pfx_errors.extend(e for e in (cold_err, warm_err) if e)
                pfx_notes.append(f"{tag}: request failed")
                continue
            pfx_errors.extend(check_prefix_hit(tag, cold, warm))
            diff_err = compare_pair(f"{tag}_cold", asdict(cold), f"{tag}_warm", asdict(warm))
            if diff_err:
                pfx_errors.append(diff_err)
            pfx_notes.append(f"{tag}: {cold.prompt_tokens}pt, hit={warm.cached_tokens}")

        if pfx_errors:
            any_fail = True
            detailed_errors.extend(pfx_errors)
            summary_rows.append(("3. Invariant: Prefix Cache vs Cold (8K & 32K)", "FAIL", "; ".join(pfx_notes)))
        else:
            summary_rows.append(("3. Invariant: Prefix Cache vs Cold (8K & 32K)", "PASS", "; ".join(pfx_notes) + " (100% identical)"))

    # ------------------------------------------------------------------
    # Check 4: Invariant 4 — Repeatability (2 consecutive runs)
    # ------------------------------------------------------------------
    print(f"[STEP] Invariant 4: Repeatability ({len(REPEAT_PROMPT_IDS)} prompts x 2 consecutive runs)...")
    rep_errors: List[str] = []
    for pid in REPEAT_PROMPT_IDS:
        p = prompt_by_id[pid]
        r1, r1_err = try_chat_stream(
            args.url, model, f"{pid}_rep1", p["messages"], max_tokens=args.max_tokens,
            seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
        )
        r2, r2_err = try_chat_stream(
            args.url, model, f"{pid}_rep2", p["messages"], max_tokens=args.max_tokens,
            seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
        )
        if r1 is None or r2 is None:
            rep_errors.extend(e for e in (r1_err, r2_err) if e)
            continue
        _, errs = compare_arms([pid], "run1", {pid: r1}, "run2", {pid: r2})
        rep_errors.extend(errs)
        _, errs = compare_arms([pid], "C=1", c1_results, "rep1", {pid: r1})
        rep_errors.extend(errs)
    if rep_errors:
        any_fail = True
        detailed_errors.extend(rep_errors)
        summary_rows.append(("4. Invariant: Repeatability (2x consecutive)", "FAIL", f"{len(rep_errors)} failed request(s) or mismatch(es)"))
    else:
        summary_rows.append(("4. Invariant: Repeatability (2x consecutive)", "PASS", f"{len(REPEAT_PROMPT_IDS)}/{len(REPEAT_PROMPT_IDS)} identical across consecutive runs"))

    # ------------------------------------------------------------------
    # Check 6 (measured before optional server restart): Quick Speed Guard (6 prompts)
    # ------------------------------------------------------------------
    speed_measurements: Dict[str, Any] = {}
    speed_errors: List[str] = []
    if not args.skip_speed:
        print(f"[STEP] Quick Speed Guard: Running {len(SPEED_GUARD_IDS)} prompts (max_tokens={args.speed_max_tokens})...")
        ms_list: List[float] = []
        tps_list: List[float] = []
        per_prompt_speed: Dict[str, Dict[str, Any]] = {}
        for pid in SPEED_GUARD_IDS:
            p = prompt_by_id[pid]
            res, err = try_chat_stream(
                args.url, model, f"{pid}_speed", p["messages"], max_tokens=args.speed_max_tokens,
                seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
            )
            if res is None:
                speed_errors.append(err)
                continue
            per_prompt_speed[pid] = {
                "steps": res.steps,
                "completion_tokens": res.completion_tokens,
                "decode_s": round(res.decode_s, 4),
                "ms_per_step": round(res.ms_per_step, 3) if res.ms_per_step is not None else None,
                "tok_per_step": round(res.tok_per_step, 4) if res.tok_per_step is not None else None,
            }
            if res.ms_per_step is not None:
                ms_list.append(res.ms_per_step)
            if res.tok_per_step is not None:
                tps_list.append(res.tok_per_step)
        if speed_errors:
            any_fail = True
            detailed_errors.extend(speed_errors)
        elif ms_list and tps_list:
            speed_measurements = {
                "median_ms_per_step": round(statistics.median(ms_list), 3),
                "median_tok_per_step": round(statistics.median(tps_list), 4),
                "max_tokens": args.speed_max_tokens,
                "prompts": per_prompt_speed,
            }

    # ------------------------------------------------------------------
    # Check 1: Invariant 1 — Draft ON vs Draft OFF (20 prompts)
    # ------------------------------------------------------------------
    inv1_row: Tuple[str, str, str]
    inv1_name = "1. Invariant: Draft ON vs Draft OFF"
    # Without a restart hook the OFF arm is whatever already serves --no-draft-url: it must be another server.
    self_compare = bool(args.no_draft_url) and not args.restart_no_draft_cmd and (
        normalize_url(args.no_draft_url) == normalize_url(args.url))
    if self_compare and not args.allow_self_compare:
        any_fail = True
        detailed_errors.append(
            f"INVARIANT_1_SAME_SERVER: --no-draft-url {args.no_draft_url} is the Draft ON server {args.url} and no "
            "--restart-no-draft-cmd was given, so both arms would be one server. Point --no-draft-url at a Draft OFF "
            "server, or pass --allow-self-compare to run it as a smoke test (reported NOT RUN)."
        )
        inv1_row = (inv1_name, "FAIL", "--no-draft-url is the Draft ON server (no restart hook)")
    elif args.no_draft_url or args.restart_no_draft_cmd:
        print("[STEP] Invariant 1: Draft ON vs Draft OFF (20 prompts)...")
        no_draft_url = args.no_draft_url or args.url
        try:
            if args.restart_no_draft_cmd:
                subprocess.run(args.restart_no_draft_cmd, shell=True, check=True)
                wait_for_health(no_draft_url)
            nd_model = discover_model(no_draft_url, args.model)
            nd_results, nd_errors = run_suite_sequential(
                no_draft_url, nd_model, PROMPTS_20, args.max_tokens, args.seed, args.timeout
            )
            inv1_same, inv1_diffs = compare_arms(all_pids, "Draft_ON", c1_results, "Draft_OFF", nd_results)
            inv1_diffs = [nd_errors[pid] for pid in all_pids if pid in nd_errors] + inv1_diffs
            arm_errs, arm_note = check_draft_arms(all_pids, c1_results, nd_results)
            if self_compare:
                # --allow-self-compare: one server on both arms proves nothing about drafting, whatever it returns.
                detailed_errors.extend(inv1_diffs + arm_errs)
                inv1_row = (inv1_name, "NOT RUN",
                            f"self-comparison of {args.url} (--allow-self-compare): {inv1_same}/{len(PROMPTS_20)} "
                            f"identical; {arm_note}")
            elif inv1_diffs or arm_errs:
                any_fail = True
                detailed_errors.extend(inv1_diffs + arm_errs)
                nd_note = f", {len(nd_errors)} Draft OFF request(s) failed" if nd_errors else ""
                inv1_row = (inv1_name, "FAIL", f"{inv1_same}/{len(PROMPTS_20)} identical{nd_note}; {arm_note}")
            else:
                inv1_row = (inv1_name, "PASS", f"{len(PROMPTS_20)}/{len(PROMPTS_20)} identical (100% SHA256 match, "
                                               f"equal token counts); {arm_note}")
        finally:
            if args.restart_draft_on_cmd:
                subprocess.run(args.restart_draft_on_cmd, shell=True, check=True)
                wait_for_health(args.url)
    else:
        if args.require_draft_off:
            any_fail = True
            detailed_errors.append("INVARIANT_1_MISSING: pass --no-draft-url or --restart-no-draft-cmd")
            inv1_row = (inv1_name, "FAIL", "no Draft OFF endpoint configured (--require-draft-off)")
        else:
            inv1_row = (inv1_name, "SKIP", "pass --no-draft-url or --restart-no-draft-cmd to enable")

    # The C=1 sweep and Check 1 head the summary
    summary_rows[0:0] = [sweep_row, inv1_row]

    # ------------------------------------------------------------------
    # Check 5 & Check 6 Evaluation: Golden Baseline & Speed Guard
    # ------------------------------------------------------------------
    if args.record:
        if any_fail:
            print("[ERROR] Refusing to write golden baseline because live invariants FAILED!", file=sys.stderr)
            summary_rows.append(("5. Golden Baseline (20 prompts)", "FAIL", "aborted --record due to invariant failure"))
            summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "aborted --record"))
        else:
            golden_payload = {
                "schema": "kimi-fast-golden-v1",
                "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model": model,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "temperature": 0.0,
                "prompts": [serialize_golden_record(c1_results[p["id"]]) for p in PROMPTS_20],
                "speed_baseline": speed_measurements,
            }
            golden_path.parent.mkdir(parents=True, exist_ok=True)
            golden_path.write_text(json.dumps(golden_payload, indent=2, ensure_ascii=False) + "\n")
            summary_rows.append(("5. Golden Baseline (20 prompts)", "RECORDED", f"saved {len(PROMPTS_20)} prompts to `{args.golden}`"))
            if speed_measurements:
                summary_rows.append((
                    "6. Quick Speed Guard (6 prompts, +/-2%)",
                    "RECORDED",
                    f"baseline `{speed_measurements['median_ms_per_step']:.2f} ms/step`, "
                    f"`{speed_measurements['median_tok_per_step']:.3f} tok/step`",
                ))
            else:
                summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "step_stats unavailable or --skip-speed"))
    else:
        if not golden_path.is_file():
            if args.require_golden:
                any_fail = True
                detailed_errors.append(f"GOLDEN_MISSING: {golden_path} not found (record after Tier 3 passes)")
                summary_rows.append(("5. Golden Baseline (20 prompts)", "FAIL", f"`{args.golden}` missing"))
            else:
                summary_rows.append((
                    "5. Golden Baseline (20 prompts)",
                    "SKIP",
                    f"golden file `{args.golden}` does not exist, so outputs were not compared to a recorded baseline "
                    "(record it with `--record` after Tier 3; `--require-golden` / `make check REQUIRE_GOLDEN=1` fails instead)",
                ))
            if args.skip_speed:
                summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "skipped via --skip-speed"))
            elif speed_measurements:
                summary_rows.append((
                    "6. Quick Speed Guard (6 prompts, +/-2%)",
                    "SKIP",
                    f"no speed baseline: golden file `{args.golden}` does not exist (current: "
                    f"`{speed_measurements['median_ms_per_step']:.2f} ms/step`, "
                    f"`{speed_measurements['median_tok_per_step']:.3f} tok/step`)",
                ))
            else:
                summary_rows.append((
                    "6. Quick Speed Guard (6 prompts, +/-2%)",
                    "SKIP",
                    f"no speed baseline (golden file `{args.golden}` does not exist) and no step_stats measured",
                ))
        else:
            golden_data = json.loads(golden_path.read_text(encoding="utf-8"))
            golden_by_id = {rec["prompt_id"]: rec for rec in golden_data.get("prompts", [])}
            g_same, g_diffs = compare_arms(all_pids, "golden", golden_by_id, "current", c1_results)
            if g_diffs:
                any_fail = True
                detailed_errors.extend(g_diffs)
                summary_rows.append(("5. Golden Baseline (20 prompts)", "FAIL", f"{g_same}/{len(PROMPTS_20)} identical vs `{args.golden}`"))
            else:
                summary_rows.append(("5. Golden Baseline (20 prompts)", "PASS", f"{len(PROMPTS_20)}/{len(PROMPTS_20)} identical vs `{args.golden}`"))

            # Check 6: Quick Speed Guard vs saved baseline
            base_speed = golden_data.get("speed_baseline") or {}
            if args.skip_speed:
                summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "skipped via --skip-speed"))
            elif not speed_measurements or not base_speed.get("median_ms_per_step"):
                summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "step_stats or baseline missing"))
            else:
                cur_ms = float(speed_measurements["median_ms_per_step"])
                cur_tps = float(speed_measurements["median_tok_per_step"])
                base_ms = float(base_speed["median_ms_per_step"])
                base_tps = float(base_speed["median_tok_per_step"])
                ms_delta = (cur_ms - base_ms) / base_ms
                tps_delta = (cur_tps - base_tps) / base_tps
                tol = args.speed_tol
                ms_ok = ms_delta <= tol  # fail if slower by > +tol
                tps_ok = tps_delta >= -tol  # fail if tok/step drops by > -tol
                detail = (
                    f"`{cur_ms:.2f}` vs `{base_ms:.2f} ms/step` ({ms_delta * 100:+.2f}%), "
                    f"`{cur_tps:.3f}` vs `{base_tps:.3f} tok/step` ({tps_delta * 100:+.2f}%)"
                )
                if not (ms_ok and tps_ok):
                    any_fail = True
                    detailed_errors.append(
                        f"SPEED_GUARD_REGRESSION (tol=+/-{tol * 100:.1f}%): {detail}"
                    )
                    summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "FAIL", detail))
                else:
                    summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "PASS", detail))

    if speed_errors:
        summary_rows = [r for r in summary_rows if not r[0].startswith("6.")]
        summary_rows.append((
            "6. Quick Speed Guard (6 prompts, +/-2%)",
            "FAIL",
            f"{len(speed_errors)}/{len(SPEED_GUARD_IDS)} requests failed (error frame, truncated or empty)",
        ))

    elapsed_s = time.monotonic() - t_suite_start
    md = _print_markdown_summary(summary_rows, elapsed_s)

    if detailed_errors:
        print("\n=== Detailed Failures ===", file=sys.stderr)
        for err in detailed_errors:
            print(err, file=sys.stderr)

    print("\n" + md)
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")

    if any_fail:
        return 1
    return EXIT_NOT_RUN if any(status == "NOT RUN" for _, status, _ in summary_rows) else 0


if __name__ == "__main__":
    sys.exit(main())
