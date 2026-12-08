#!/usr/bin/env python3
"""Tier-2 cluster invariant & golden regression suite for kimi-fast (target <= 5 min).

Python 3 standard library only (zero external dependencies).

Checks:
  1. Invariant 1 — Draft ON vs Draft OFF:
     100% identical outputs across 20 deterministic prompts (T=0, max_tokens=64, seed=42).
     Provide --no-draft-url <URL> or --restart-no-draft-cmd <CMD> (and optional
     --restart-draft-on-cmd <CMD>) to run both arms; otherwise marked SKIP (or FAIL
     with --require-draft-off).
  2. Invariant 2 — C=1 vs C=4:
     4 concurrent deterministic prompts at C=4 must match C=1 outputs 100% identically.
  3. Invariant 3 — Prefix Cache Hit vs Cold Scratch (8K & 32K):
     Fresh cold prompt (cached_tokens == 0) vs warm cached repeat (cached_tokens > 0)
     must produce 100% identical outputs at both ~8K and ~32K context.
  4. Invariant 4 — Repeatability:
     2 consecutive runs of the same prompts produce 100% identical outputs.
  5. Golden Baseline (tests/golden_20.json):
     All 20 deterministic prompts match saved golden SHA256 & exact text.
     Use --record ONLY after Tier-3 pre-release gate passes to create/refresh goldens.
  6. Quick Speed Guard:
     Median ms/step and tok/step across 6 prompts within +/-2% threshold of saved
     baseline in tests/golden_20.json.

Prints a clean Markdown PASS/FAIL summary table ready to paste into a GitHub PR.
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
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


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

    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    finish_reason = ""
    usage: Dict[str, Any] = {}

    t_start = time.monotonic()
    t_first_tok: Optional[float] = None
    t_last_tok: Optional[float] = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} on {prompt_id}: {err_body[:400]}")

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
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

    t_end = time.monotonic()
    total_s = t_end - t_start
    ttft_s = (t_first_tok - t_start) if t_first_tok is not None else total_s
    decode_s = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None) else 0.0

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    tool_calls_list = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    tool_calls_json = (
        json.dumps(tool_calls_list, sort_keys=True, separators=(",", ":"))
        if tool_calls_list
        else ""
    )

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(ptd.get("cached_tokens") or 0)
    step_stats = usage.get("step_stats") or {}
    steps = int(step_stats.get("steps") or 0)
    draft_tokens = int(step_stats.get("draft_tokens") or 0)
    accepted_tokens = int(step_stats.get("accepted_tokens") or 0)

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

def run_suite_sequential(
    base_url: str,
    model: str,
    prompts: Sequence[Dict[str, Any]],
    max_tokens: int,
    seed: int,
    timeout: float,
) -> Dict[str, CompletionResult]:
    out: Dict[str, CompletionResult] = {}
    for p in prompts:
        res = run_chat_stream(
            base_url=base_url,
            model=model,
            prompt_id=p["id"],
            messages=p["messages"],
            max_tokens=max_tokens,
            seed=seed,
            enable_thinking=p.get("enable_thinking"),
            timeout=timeout,
        )
        out[p["id"]] = res
    return out


def run_suite_concurrent(
    base_url: str,
    model: str,
    prompts: Sequence[Dict[str, Any]],
    max_tokens: int,
    seed: int,
    timeout: float,
    workers: int = 4,
) -> Dict[str, CompletionResult]:
    out: Dict[str, CompletionResult] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                run_chat_stream,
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
            res = fut.result()
            out[res.prompt_id] = res
    return out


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
    lines.append(f"_Total wall time: `{elapsed_s:.1f}s`_")
    return "\n".join(lines)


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
    ap.add_argument("--require-golden", action="store_true", help="Fail if golden file does not exist yet")
    ap.add_argument("--skip-longctx", action="store_true", help="Skip Invariant 3 (8K/32K prefix cache check)")
    ap.add_argument("--skip-speed", action="store_true", help="Skip Check 6 (Quick Speed Guard)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument("--out-md", default=None, help="Optional file path to write the Markdown summary table")
    args = ap.parse_args(argv)

    t_suite_start = time.monotonic()
    prompt_by_id = {p["id"]: p for p in PROMPTS_20}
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
    c1_results = run_suite_sequential(
        args.url, model, PROMPTS_20, args.max_tokens, args.seed, args.timeout
    )

    # ------------------------------------------------------------------
    # Check 2: Invariant 2 — C=1 vs C=4
    # ------------------------------------------------------------------
    print(f"[STEP] Invariant 2: Running C=4 concurrent batch ({len(C4_PROMPT_IDS)} prompts)...")
    c4_prompts = [prompt_by_id[pid] for pid in C4_PROMPT_IDS]
    c4_results = run_suite_concurrent(
        args.url, model, c4_prompts, args.max_tokens, args.seed, args.timeout, workers=4
    )
    c4_diffs: List[str] = []
    for pid in C4_PROMPT_IDS:
        err = compare_pair("C=1", asdict(c1_results[pid]), "C=4", asdict(c4_results[pid]))
        if err:
            c4_diffs.append(err)
    if c4_diffs:
        any_fail = True
        detailed_errors.extend(c4_diffs)
        summary_rows.append(("2. Invariant: C=1 vs C=4", "FAIL", f"{len(C4_PROMPT_IDS) - len(c4_diffs)}/{len(C4_PROMPT_IDS)} identical"))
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
            cold = run_chat_stream(
                args.url, model, f"pfx_{tag}_cold", msgs, max_tokens=args.max_tokens,
                seed=args.seed, enable_thinking=False, timeout=max(args.timeout, 300.0)
            )
            warm = run_chat_stream(
                args.url, model, f"pfx_{tag}_warm", msgs, max_tokens=args.max_tokens,
                seed=args.seed, enable_thinking=False, timeout=max(args.timeout, 300.0)
            )
            if cold.cached_tokens != 0:
                pfx_errors.append(
                    f"PREFIX_COLD_NOT_FRESH `{tag}`: expected cached_tokens==0 on fresh nonce, got {cold.cached_tokens}"
                )
            if warm.cached_tokens <= 0:
                pfx_errors.append(
                    f"PREFIX_WARM_NO_HIT `{tag}`: expected cached_tokens>0 on repeat, got {warm.cached_tokens}"
                )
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
        r1 = run_chat_stream(
            args.url, model, f"{pid}_rep1", p["messages"], max_tokens=args.max_tokens,
            seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
        )
        r2 = run_chat_stream(
            args.url, model, f"{pid}_rep2", p["messages"], max_tokens=args.max_tokens,
            seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
        )
        err = compare_pair("run1", asdict(r1), "run2", asdict(r2))
        if err:
            rep_errors.append(err)
        err_c1 = compare_pair("C=1", asdict(c1_results[pid]), "rep1", asdict(r1))
        if err_c1:
            rep_errors.append(err_c1)
    if rep_errors:
        any_fail = True
        detailed_errors.extend(rep_errors)
        summary_rows.append(("4. Invariant: Repeatability (2x consecutive)", "FAIL", f"{len(rep_errors)} mismatch(es)"))
    else:
        summary_rows.append(("4. Invariant: Repeatability (2x consecutive)", "PASS", f"{len(REPEAT_PROMPT_IDS)}/{len(REPEAT_PROMPT_IDS)} identical across consecutive runs"))

    # ------------------------------------------------------------------
    # Check 6 (measured before optional server restart): Quick Speed Guard (6 prompts)
    # ------------------------------------------------------------------
    speed_measurements: Dict[str, Any] = {}
    if not args.skip_speed:
        print(f"[STEP] Quick Speed Guard: Running {len(SPEED_GUARD_IDS)} prompts (max_tokens={args.speed_max_tokens})...")
        ms_list: List[float] = []
        tps_list: List[float] = []
        per_prompt_speed: Dict[str, Dict[str, Any]] = {}
        for pid in SPEED_GUARD_IDS:
            p = prompt_by_id[pid]
            res = run_chat_stream(
                args.url, model, f"{pid}_speed", p["messages"], max_tokens=args.speed_max_tokens,
                seed=args.seed, enable_thinking=p.get("enable_thinking"), timeout=args.timeout
            )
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
        if ms_list and tps_list:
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
    if args.no_draft_url or args.restart_no_draft_cmd:
        print("[STEP] Invariant 1: Draft ON vs Draft OFF (20 prompts)...")
        no_draft_url = args.no_draft_url or args.url
        try:
            if args.restart_no_draft_cmd:
                subprocess.run(args.restart_no_draft_cmd, shell=True, check=True)
                wait_for_health(no_draft_url)
            nd_model = discover_model(no_draft_url, args.model)
            nd_results = run_suite_sequential(
                no_draft_url, nd_model, PROMPTS_20, args.max_tokens, args.seed, args.timeout
            )
            inv1_diffs: List[str] = []
            for p in PROMPTS_20:
                pid = p["id"]
                err = compare_pair("Draft_ON", asdict(c1_results[pid]), "Draft_OFF", asdict(nd_results[pid]))
                if err:
                    inv1_diffs.append(err)
            if inv1_diffs:
                any_fail = True
                detailed_errors.extend(inv1_diffs)
                inv1_row = ("1. Invariant: Draft ON vs Draft OFF", "FAIL", f"{len(PROMPTS_20) - len(inv1_diffs)}/{len(PROMPTS_20)} identical")
            else:
                inv1_row = ("1. Invariant: Draft ON vs Draft OFF", "PASS", f"{len(PROMPTS_20)}/{len(PROMPTS_20)} identical (100% SHA256 match)")
        finally:
            if args.restart_draft_on_cmd:
                subprocess.run(args.restart_draft_on_cmd, shell=True, check=True)
                wait_for_health(args.url)
    else:
        if args.require_draft_off:
            any_fail = True
            detailed_errors.append("INVARIANT_1_MISSING: pass --no-draft-url or --restart-no-draft-cmd")
            inv1_row = ("1. Invariant: Draft ON vs Draft OFF", "FAIL", "no Draft OFF endpoint configured (--require-draft-off)")
        else:
            inv1_row = ("1. Invariant: Draft ON vs Draft OFF", "SKIP", "pass --no-draft-url or --restart-no-draft-cmd to enable")

    # Insert Check 1 at the top of summary_rows
    summary_rows.insert(0, inv1_row)

    # ------------------------------------------------------------------
    # Check 5 & Check 6 Evaluation: Golden Baseline & Speed Guard
    # ------------------------------------------------------------------
    golden_path = Path(args.golden)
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
                summary_rows.append(("5. Golden Baseline (20 prompts)", "SKIP", f"`{args.golden}` not recorded yet (run `--record` after Tier 3)"))
            if speed_measurements:
                summary_rows.append((
                    "6. Quick Speed Guard (6 prompts, +/-2%)",
                    "SKIP",
                    f"no baseline yet (current: `{speed_measurements['median_ms_per_step']:.2f} ms/step`, "
                    f"`{speed_measurements['median_tok_per_step']:.3f} tok/step`)",
                ))
            else:
                summary_rows.append(("6. Quick Speed Guard (6 prompts, +/-2%)", "SKIP", "skipped or no baseline"))
        else:
            golden_data = json.loads(golden_path.read_text(encoding="utf-8"))
            golden_by_id = {rec["prompt_id"]: rec for rec in golden_data.get("prompts", [])}
            g_diffs: List[str] = []
            for p in PROMPTS_20:
                pid = p["id"]
                if pid not in golden_by_id:
                    g_diffs.append(f"GOLDEN_PROMPT_MISSING: `{pid}` not in {args.golden}")
                    continue
                err = compare_pair("golden", golden_by_id[pid], "current", asdict(c1_results[pid]))
                if err:
                    g_diffs.append(err)
            if g_diffs:
                any_fail = True
                detailed_errors.extend(g_diffs)
                summary_rows.append(("5. Golden Baseline (20 prompts)", "FAIL", f"{len(PROMPTS_20) - len(g_diffs)}/{len(PROMPTS_20)} identical vs `{args.golden}`"))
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

    elapsed_s = time.monotonic() - t_suite_start
    md = _print_markdown_summary(summary_rows, elapsed_s)

    if detailed_errors:
        print("\n=== Detailed Failures ===", file=sys.stderr)
        for err in detailed_errors:
            print(err, file=sys.stderr)

    print("\n" + md)
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")

    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
