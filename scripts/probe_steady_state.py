#!/usr/bin/env python3
"""Steady-state concurrent decode probe for an OpenAI-compatible `kimi-serve` endpoint.

For each concurrency level C it starts C streaming chat requests together (`T=0`, thinking off,
`max_tokens` tokens each) and reports:
  1) the full-run aggregate (first token of any stream .. last token of any stream), and
  2) the steady-state C-way window [max(first_tok_t) + 0.8 s, min(end_t) - 0.05 s], in which every
     stream is decoding: no prefill, no first-step graph capture, no tail drain.

Batch steps are not reported by the server. They are ESTIMATED from the client side: SSE token events
inside the window are clustered into steps (a gap > 15 ms starts a new step), so step counts and the
per-step times below are estimates from token arrival times, not engine timings. `/metrics` is polled
every 0.25 s for draft / accepted token counters. Reported per level:
  - ms per batch step (median, mean, p10, p90, min, max)     [estimated from SSE arrival times]
  - tokens per batch step and aggregate tok/s               [estimated from SSE arrival times]
  - rows per batch step (= C + draft tokens per batch step, from /metrics deltas, assuming every
    stream drafts once per batch step)

A window is flagged (`window_valid: false`, `window_warnings`, and `[WARN: non-full-C / small window]` on
the console) when fewer than --min-window-steps steps were inferred, or when no inferred step had all C
streams (`ss_full_c_step_frac == 0`): such a window does not measure C-way steady-state decode.

Every stream must end with `data: [DONE]` after a frame with a `finish_reason`, and no frame may carry
an `error` object. A failed or truncated stream stops the run: the failure is printed, the JSON is
written with `"ok": false`, and the exit status is 1.

Standard library only. This is the probe behind the `probe_steady_state` tables in docs/benchmarks.md;
the measurement logic is unchanged from the `v1.3.0` reference runs. Added afterwards: the command
line, the stream checks, and the window flags (the archived `v1.3.0` JSON files predate the flags).

Example (the `v1.3.0` reference protocol):
  python3 scripts/probe_steady_state.py --url http://127.0.0.1:8199 \
      --conc 1,2,4,8,16 --max-tokens 256 --out steady_state.json
"""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:8199"
DEFAULT_MODEL_ID = "Kimi-K3.1-Pro-exlr8-k1p5"

# Set from --url in main().
URL = DEFAULT_BASE_URL + "/v1/chat/completions"
HEALTH = DEFAULT_BASE_URL + "/health"
METRICS = DEFAULT_BASE_URL + "/metrics"
MODEL_ID = DEFAULT_MODEL_ID

# A steady-state window with fewer inferred steps than this is flagged (--min-window-steps).
MIN_WINDOW_STEPS = 10
WARN_MARK = "[WARN: non-full-C / small window]"
SS_SOURCE = ("estimated from SSE token arrival times (events clustered into batch steps by a 15 ms gap); "
             "not engine step timings")


class StreamError(RuntimeError):
    """A streaming request failed: HTTP error, SSE error frame, bad JSON, or no terminal frame."""


class LevelError(RuntimeError):
    """One or more streams of a concurrency level failed."""

    def __init__(self, label, conc, failures):
        self.label, self.conc, self.failures = label, conc, failures
        detail = "; ".join(f"prompt {f['prompt_id']} (stream {f['stream_idx']}): {f['error']}" for f in failures)
        super().__init__(f"[{label}] C={conc}: {len(failures)} of {conc} streams failed: {detail}")

PROMPTS = [
    (
        "prose_0",
        "Write a detailed, comprehensive technical essay (at least 600 words) explaining how "
        "modern deep-sea hydrothermal vent ecosystems function without sunlight, covering "
        "chemosynthetic bacteria, tube worm symbiosis, mineral chimney formation, and evolutionary adaptations.",
    ),
    (
        "code_0",
        "Write a complete, well-documented Python implementation of a Red-Black Tree supporting "
        "insert, delete, search, in-order traversal, and tree-invariant validation, with full helper "
        "methods for rotations and rebalancing. Output thorough, self-contained code.",
    ),
    (
        "prose_1",
        "Write a detailed historical analysis (at least 600 words) of how the invention of the "
        "mechanical marine chronometer transformed eighteenth-century oceanic navigation, global trade, "
        "naval logistics, and cartography, including John Harrison's engineering breakthroughs.",
    ),
    (
        "code_1",
        "Implement a complete, production-quality thread-safe LRU cache with TTL expiration in C++17 "
        "using std::unordered_map, std::list, std::shared_mutex, and std::chrono::steady_clock. "
        "Include get, put, evict_expired, stats tracking, and thorough inline documentation.",
    ),
    (
        "prose_2",
        "Write a thorough engineering comparison (at least 600 words) of suspension bridges versus "
        "cable-stayed bridges for long-span river and strait crossings, examining load paths, "
        "aerodynamic flutter, anchorage geology, construction sequencing, and maintenance life cycles.",
    ),
    (
        "code_2",
        "Write a complete Rust implementation of an A* pathfinding engine on a weighted 2D grid "
        "supporting diagonal movement, custom heuristic functions, obstacle maps, path reconstruction, "
        "and comprehensive unit tests using only the standard library.",
    ),
    (
        "prose_3",
        "Write a comprehensive scientific explanation (at least 600 words) of how sourdough "
        "fermentation alters wheat dough chemistry, gluten network rheology, phytic acid breakdown, "
        "organic acid flavor compounds, and staling resistance compared to commercial baker's yeast.",
    ),
    (
        "code_3",
        "Write a complete Python implementation of an async HTTP/1.1 connection pool and token-bucket "
        "rate limiter using asyncio, supporting per-host concurrency caps, exponential backoff retries, "
        "graceful shutdown, and structured metrics counters.",
    ),
    (
        "prose_4",
        "Write a detailed technical essay (at least 600 words) explaining how Roman hydraulic "
        "concrete achieves multi-millennial durability in marine environments, covering pozzolanic "
        "ash chemistry, Al-tobermorite crystallization, lime clast self-healing, and modern comparisons.",
    ),
    (
        "code_4",
        "Write a complete Python implementation of a persistent immutable B+ Tree supporting range "
        "queries, snapshot isolation, bulk loading, and structural integrity verification, with clean "
        "node classes and comprehensive docstrings.",
    ),
    (
        "prose_5",
        "Write a thorough technical analysis (at least 600 words) of how geothermal binary-cycle "
        "power plants extract heat from moderate-temperature brine reservoirs, covering organic Rankine "
        "working fluids, scaling prevention, reinjection wells, and thermodynamic efficiency limits.",
    ),
    (
        "code_5",
        "Implement a complete, well-structured C++17 lock-free single-producer single-consumer ring "
        "buffer with cache-line padding, acquire-release memory ordering, batch push/pop methods, "
        "and a comprehensive correctness test harness.",
    ),
    (
        "prose_6",
        "Write a comprehensive technical essay (at least 600 words) explaining how modern submarine "
        "fiber-optic cables transmit multi-terabit signals across ocean basins, covering erbium-doped "
        "fiber amplifiers, dispersion management, wavelength multiplexing, and repeater power feeding.",
    ),
    (
        "code_6",
        "Write a complete Python implementation of a deterministic Raft consensus state machine core "
        "supporting leader election, log replication, commit index advancement, snapshot compaction, "
        "and simulated network partition tests.",
    ),
    (
        "prose_7",
        "Write a detailed scientific analysis (at least 600 words) of how stratospheric sudden "
        "warming events originate from planetary Rossby wave breaking, reverse polar vortex winds, "
        "and couple downward to alter tropospheric jet streams and winter weather patterns.",
    ),
    (
        "code_7",
        "Write a complete Rust implementation of an adaptive radix tree (ART) supporting Node4, "
        "Node16, Node48, and Node256 layouts with path compression, prefix lookup, iteration, and "
        "extensive unit tests using only the standard library.",
    ),
]


def wait_healthy(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(HEALTH, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s")


def scrape_metrics():
    try:
        txt = urllib.request.urlopen(METRICS, timeout=5).read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        k, v = line.rsplit(" ", 1)
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def stream_one(stream_idx, prompt_id, prompt_text, max_tokens=256, barrier=None, delay_s=0.0, timeout=600):
    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})

    if barrier is not None:
        barrier.wait()
    if delay_s > 0.0:
        time.sleep(delay_s)

    req_start = time.perf_counter()
    first_tok_t = None
    chunks = []
    events = []  # (timestamp, stream_idx)
    usage = {}
    finish_reason = None

    saw_done = False
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read(300).decode("utf-8", errors="replace").strip()
        raise StreamError(f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, OSError) as e:
        raise StreamError(f"request failed: {e}") from None
    with resp:
        if resp.status != 200:
            raise StreamError(f"HTTP {resp.status}")
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                raise StreamError(f"malformed SSE frame: {payload[:200]!r}") from None
            if not isinstance(obj, dict):
                raise StreamError(f"unexpected SSE frame: {payload[:200]!r}")
            if obj.get("error") is not None:
                raise StreamError(f"server error frame: {json.dumps(obj['error'])[:300]}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason") is not None:
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                piece = delta.get("content") or ""
                if not piece and delta.get("reasoning_content"):
                    piece = delta["reasoning_content"]
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    chunks.append(piece)
                    events.append((now, stream_idx))

    end_t = time.perf_counter()
    if not saw_done:
        raise StreamError(f"stream ended without data: [DONE] after {len(events)} token events (truncated)")
    if finish_reason is None:
        raise StreamError(f"stream ended without a finish_reason after {len(events)} token events")
    if first_tok_t is None:
        first_tok_t = end_t
    text = "".join(chunks)
    ctok = int(usage.get("completion_tokens") or len(chunks))
    ptok = int(usage.get("prompt_tokens") or 0)
    ttft_s = first_tok_t - req_start
    decode_s = max(end_t - first_tok_t, 1e-6)
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return {
        "stream_idx": stream_idx,
        "prompt_id": prompt_id,
        "ptok": ptok,
        "ctok": ctok,
        "n_events": len(events),
        "finish_reason": finish_reason,
        "req_start_t": req_start,
        "first_tok_t": first_tok_t,
        "end_t": end_t,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "wall_s": round(end_t - req_start, 4),
        "dec_tok_s": round(ctok / decode_s, 3),
        "sha256": sha256,
        "events": events,
    }


def analyze_steady_window(streams, metrics_samples, conc, min_steps=MIN_WINDOW_STEPS):
    """Extract pure steady-state C-way decode window [max(first_tok)+0.8s, min(end)-0.05s]."""
    max_first = max(s["first_tok_t"] for s in streams)
    min_end = min(s["end_t"] for s in streams)
    # Wait 0.8s after last stream's first token so step-1 DSpark priming & cold CUDA graph capture finish!
    t_lo = max_first + 0.80
    t_hi = min_end - 0.05
    if t_hi <= t_lo + 0.5:
        # Fallback to tighter margin if window is short
        t_lo = max_first + 0.35
        t_hi = min_end - 0.02

    # Collect all SSE token events inside [t_lo, t_hi]
    ev = []
    for s in streams:
        for (ts, sidx) in s["events"]:
            if t_lo <= ts <= t_hi:
                ev.append((ts, sidx))
    ev.sort(key=lambda x: x[0])

    # Cluster events into batch steps (gap > 15ms separates distinct GPU batch steps!)
    clusters = []
    for ts, sidx in ev:
        if not clusters or (ts - clusters[-1]["t_last"]) > 0.015:
            clusters.append({"t_first": ts, "t_last": ts, "count": 1, "streams": {sidx}})
        else:
            clusters[-1]["t_last"] = ts
            clusters[-1]["count"] += 1
            clusters[-1]["streams"].add(sidx)

    # Drop first and last cluster boundary edge effects, compute inter-step intervals
    step_dts_ms = []
    for i in range(1, len(clusters)):
        dt_ms = (clusters[i]["t_first"] - clusters[i - 1]["t_first"]) * 1000.0
        step_dts_ms.append(dt_ms)

    # Filter out any single crazy outlier? No, report BOTH raw and trimmed (p10..p90) + all counts!
    ss_steps = len(step_dts_ms)
    if ss_steps >= 2:
        t_win_start = clusters[0]["t_first"]
        t_win_end = clusters[-1]["t_first"]
        ss_dur_s = max(t_win_end - t_win_start, 1e-6)
        # Tokens emitted across the ss_steps intervals (clusters[1..end])
        ss_events = sum(c["count"] for c in clusters[1:])
        # Scale event count by ctok / n_events ratio (normally 1.000 since 1 SSE chunk = 1 token)
        tok_per_ev = sum(s["ctok"] for s in streams) / max(sum(s["n_events"] for s in streams), 1)
        ss_toks = ss_events * tok_per_ev
        sorted_dts = sorted(step_dts_ms)
        p10 = sorted_dts[max(0, int(0.10 * (ss_steps - 1)))]
        p50 = statistics.median(sorted_dts)
        p90 = sorted_dts[min(ss_steps - 1, int(0.90 * (ss_steps - 1)))]
        mean_ms = statistics.mean(sorted_dts)
        min_ms = sorted_dts[0]
        max_ms = sorted_dts[-1]
        active_streams_per_step = [len(c["streams"]) for c in clusters[1:]]
        full_c_frac = sum(1 for x in active_streams_per_step if x == conc) / max(len(active_streams_per_step), 1)
    else:
        t_win_start, t_win_end, ss_dur_s, ss_toks = t_lo, t_hi, 0.0, 0.0
        p10 = p50 = p90 = mean_ms = min_ms = max_ms = None
        full_c_frac = 0.0

    # Match /metrics poller samples strictly inside [t_lo, t_hi]
    in_samples = [m for m in metrics_samples if t_lo <= m["t"] <= t_hi]
    m_ss = {}
    if len(in_samples) >= 2:
        a, b = in_samples[0], in_samples[-1]
        dt = max(b["t"] - a["t"], 1e-6)
        d_seq_steps = b["steps"] - a["steps"]
        d_draft = b["draft"] - a["draft"]
        d_acc = b["acc"] - a["acc"]
        est_batch_steps = d_seq_steps / conc if conc > 0 else 0.0
        m_ss = {
            "sample_dur_s": round(dt, 4),
            "d_seq_steps": int(round(d_seq_steps)),
            "est_batch_steps": round(est_batch_steps, 2),
            "d_draft_tok": int(round(d_draft)),
            "d_acc_tok": int(round(d_acc)),
            "ms_per_batch_step": round(dt * 1000.0 / est_batch_steps, 2) if est_batch_steps > 0 else None,
            "draft_per_seq_step": round(d_draft / d_seq_steps, 3) if d_seq_steps > 0 else None,
            "acc_per_seq_step": round(d_acc / d_seq_steps, 3) if d_seq_steps > 0 else None,
            "rows_per_batch_step": round(conc + (d_draft / est_batch_steps), 3) if est_batch_steps > 0 else None,
            "tok_per_batch_step": round((d_seq_steps + d_acc) / est_batch_steps, 3) if est_batch_steps > 0 else None,
            "agg_tok_s": round((d_seq_steps + d_acc) / dt, 3),
        }

    warnings = []
    if ss_steps < min_steps:
        warnings.append(f"only {ss_steps} inferred steps (< {min_steps}): window too small")
    if full_c_frac == 0.0:
        warnings.append(f"no inferred step had all {conc} streams (ss_full_c_step_frac = 0): not a C-way window")

    return {
        "window_valid": not warnings,
        "window_warnings": warnings,
        "ss_source": SS_SOURCE,
        "window_s": round(max(t_hi - t_lo, 0.0), 4),
        "ss_dur_s": round(ss_dur_s, 4),
        "ss_batch_steps": ss_steps,
        "ss_tokens": round(ss_toks, 1),
        "ss_step_ms_median": round(p50, 2) if p50 is not None else None,
        "ss_step_ms_mean": round(mean_ms, 2) if mean_ms is not None else None,
        "ss_step_ms_p10": round(p10, 2) if p10 is not None else None,
        "ss_step_ms_p90": round(p90, 2) if p90 is not None else None,
        "ss_step_ms_min": round(min_ms, 2) if min_ms is not None else None,
        "ss_step_ms_max": round(max_ms, 2) if max_ms is not None else None,
        "ss_tok_per_batch_step": round(ss_toks / ss_steps, 3) if ss_steps > 0 else None,
        "ss_agg_tok_s": round(ss_toks / ss_dur_s, 3) if ss_dur_s > 0 else None,
        "ss_full_c_step_frac": round(full_c_frac, 3),
        "metrics_ss": m_ss,
    }


def run_level(conc, max_tokens=256, tag=None, min_steps=MIN_WINDOW_STEPS):
    selected = PROMPTS[:conc]
    barrier = threading.Barrier(conc)
    metrics_samples = []
    stop_poll = threading.Event()

    def poll_loop():
        while not stop_poll.is_set():
            t = time.perf_counter()
            m = scrape_metrics()
            if m:
                metrics_samples.append({
                    "t": t,
                    "steps": m.get("vllm:spec_decode_num_drafts", 0.0),
                    "draft": m.get("vllm:spec_decode_num_draft_tokens", 0.0),
                    "acc": m.get("vllm:spec_decode_num_accepted_tokens", 0.0),
                })
            stop_poll.wait(0.25)

    m0 = scrape_metrics()
    poller = threading.Thread(target=poll_loop, daemon=True)
    poller.start()
    block_start = time.perf_counter()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(
                    stream_one,
                    idx,
                    pid,
                    ptxt,
                    max_tokens,
                    barrier,
                    (0.0 if idx == 0 else (0.005 * idx)),
                )
                for idx, (pid, ptxt) in enumerate(selected)
            ]
            streams, failures = [], []
            for idx, f in enumerate(futs):
                try:
                    streams.append(f.result())
                except Exception as e:  # noqa: BLE001 - every failure is reported with its prompt
                    failures.append({"stream_idx": idx, "prompt_id": selected[idx][0],
                                     "error": f"{type(e).__name__}: {e}" if not isinstance(e, StreamError) else str(e)})
            if failures:
                raise LevelError(tag or f"C{conc}", conc, failures)
    finally:
        stop_poll.set()
        poller.join(timeout=2)

    block_end = time.perf_counter()
    m1 = scrape_metrics()

    ss = analyze_steady_window(streams, metrics_samples, conc, min_steps)

    min_req_start = min(s["req_start_t"] for s in streams)
    min_first_tok = min(s["first_tok_t"] for s in streams)
    max_end = max(s["end_t"] for s in streams)
    sum_ctok = sum(s["ctok"] for s in streams)
    sum_ptok = sum(s["ptok"] for s in streams)

    overlap_s = max(max_end - min_first_tok, 1e-6)
    total_wall_s = max(max_end - min_req_start, 1e-6)
    agg_tok_s = sum_ctok / overlap_s
    total_wall_tok_s = sum_ctok / total_wall_s

    d_seq_steps = m1.get("vllm:spec_decode_num_drafts", 0.0) - m0.get("vllm:spec_decode_num_drafts", 0.0)
    d_draft_tok = m1.get("vllm:spec_decode_num_draft_tokens", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens", 0.0)
    d_acc_tok = m1.get("vllm:spec_decode_num_accepted_tokens", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens", 0.0)

    clean_streams = []
    for s in streams:
        cs = {k: v for k, v in s.items() if k not in ("req_start_t", "first_tok_t", "end_t", "events")}
        cs["rel_start_s"] = round(s["req_start_t"] - min_req_start, 4)
        cs["rel_first_tok_s"] = round(s["first_tok_t"] - min_req_start, 4)
        cs["rel_end_s"] = round(s["end_t"] - min_req_start, 4)
        clean_streams.append(cs)

    res = {
        "label": tag or f"C{conc}",
        "conc": conc,
        "max_tokens": max_tokens,
        "sum_ptok": sum_ptok,
        "sum_ctok": sum_ctok,
        "overlap_s": round(overlap_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "block_wall_s": round(block_end - block_start, 4),
        "agg_tok_s": round(agg_tok_s, 3),
        "total_wall_tok_s": round(total_wall_tok_s, 3),
        "med_stream_tok_s": round(statistics.median([s["dec_tok_s"] for s in streams]), 3),
        "med_ttft_s": round(statistics.median([s["ttft_s"] for s in streams]), 4),
        "max_ttft_s": round(max(s["ttft_s"] for s in streams), 4),
        "metrics_delta": {
            "seq_steps": int(round(d_seq_steps)),
            "draft_tokens": int(round(d_draft_tok)),
            "accepted_tokens": int(round(d_acc_tok)),
            "draft_per_seq_step": round(d_draft_tok / d_seq_steps, 3) if d_seq_steps > 0 else None,
            "acc_per_seq_step": round(d_acc_tok / d_seq_steps, 3) if d_seq_steps > 0 else None,
        },
        "steady_state": ss,
        "streams": clean_streams,
    }
    mss = ss.get("metrics_ss") or {}
    warn = "" if ss["window_valid"] else f" {WARN_MARK} " + "; ".join(ss["window_warnings"])
    print(
        f"[{res['label']:6s}] SS (est. from SSE): steps={ss['ss_batch_steps']:3d} "
        f"med={ss['ss_step_ms_median']}ms (mean={ss['ss_step_ms_mean']} p10={ss['ss_step_ms_p10']} p90={ss['ss_step_ms_p90']}) | "
        f"rows/st={mss.get('rows_per_batch_step')} tok/st={ss['ss_tok_per_batch_step']} "
        f"agg={ss['ss_agg_tok_s']} tok/s | "
        f"full_agg={agg_tok_s:.2f} med_ttft={res['med_ttft_s']:.3f}s{warn}",
        flush=True,
    )
    return res


def detect_model_id(base_url, fallback):
    """Return the first id served at /v1/models (kimi-serve serves exactly one)."""
    try:
        with urllib.request.urlopen(base_url + "/v1/models", timeout=5) as r:
            data = json.load(r).get("data") or []
        if data and data[0].get("id"):
            return data[0]["id"]
    except Exception:
        pass
    return fallback


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Steady-state concurrent decode probe for a kimi-serve (OpenAI-compatible) endpoint.",
        epilog="Per-step values (steps, ms/step, tok/step, steady-state tok/s) are ESTIMATES inferred from SSE "
               "token arrival times (15 ms gap clustering), not engine timings. Windows with fewer than "
               "--min-window-steps inferred steps or with no full-C step are flagged window_valid=false and "
               "marked '%s'. Exit status 1 if any stream fails (HTTP error, SSE error frame, or no "
               "[DONE]/finish_reason); the JSON is then written with \"ok\": false." % WARN_MARK,
    )
    ap.add_argument("--url", default=DEFAULT_BASE_URL,
                    help="server base URL without /v1 (default: %(default)s)")
    ap.add_argument("--conc", default="1,2,4,8,16",
                    help="comma-separated concurrency levels, run in order (default: %(default)s; max 16)")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="max_tokens per stream (default: %(default)s)")
    ap.add_argument("--reps", type=int, default=1,
                    help="run the whole --conc list this many times (default: %(default)s)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the single 16-token warm-up request")
    ap.add_argument("--model", default=None,
                    help="model id to request (default: first id from /v1/models, else %s)" % DEFAULT_MODEL_ID)
    ap.add_argument("--health-timeout", type=int, default=180,
                    help="seconds to wait for /health before giving up (default: %(default)s)")
    ap.add_argument("--min-window-steps", type=int, default=MIN_WINDOW_STEPS,
                    help="flag steady-state windows with fewer inferred steps (default: %(default)s)")
    args = ap.parse_args(argv)
    try:
        args.concs = [int(x.strip()) for x in args.conc.split(",") if x.strip()]
    except ValueError:
        ap.error("--conc must be a comma-separated list of integers")
    if not args.concs or any(c < 1 or c > len(PROMPTS) for c in args.concs):
        ap.error("--conc levels must be between 1 and %d" % len(PROMPTS))
    if args.max_tokens < 1 or args.reps < 1 or args.min_window_steps < 1:
        ap.error("--max-tokens, --reps and --min-window-steps must be >= 1")
    return args


def main(argv=None):
    global URL, HEALTH, METRICS, MODEL_ID
    args = parse_args(argv)
    base = args.url.rstrip("/")
    URL = base + "/v1/chat/completions"
    HEALTH = base + "/health"
    METRICS = base + "/metrics"

    try:
        wait_healthy(args.health_timeout)
    except RuntimeError as e:
        print(f"probe_steady_state: {e}", file=sys.stderr)
        return 1
    MODEL_ID = args.model or detect_model_id(base, DEFAULT_MODEL_ID)

    payload = {
        "ok": True,
        "concs": args.concs,
        "max_tokens": args.max_tokens,
        "min_window_steps": args.min_window_steps,
        "warmup": None,
        "runs": [],
    }
    if args.reps > 1:
        payload["reps"] = args.reps
    failure = None
    try:
        if not args.no_warmup:
            try:
                w = stream_one(0, "warmup", "Say hello in one brief sentence.", max_tokens=16)
            except Exception as e:  # noqa: BLE001
                raise LevelError("warmup", 1, [{"stream_idx": 0, "prompt_id": "warmup", "error": str(e)}]) from None
            payload["warmup"] = {"ctok": w["ctok"], "ttft_s": w["ttft_s"], "wall_s": w["wall_s"]}
            print(f"[warmup] ctok={w['ctok']} ttft={w['ttft_s']}s wall={w['wall_s']}s", flush=True)

        idx = 0
        for _ in range(args.reps):
            for c in args.concs:
                payload["runs"].append(run_level(c, max_tokens=args.max_tokens, tag=f"C{c}_{idx}",
                                                 min_steps=args.min_window_steps))
                idx += 1
    except LevelError as e:
        failure = e
        payload["ok"] = False
        payload["failure"] = {"label": e.label, "conc": e.conc, "failed_streams": e.failures}
        print(f"FAILED {e}", file=sys.stderr, flush=True)

    flagged = [r["label"] for r in payload["runs"] if not r["steady_state"]["window_valid"]]
    payload["flagged_windows"] = flagged
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    if flagged:
        print(f"{WARN_MARK} {len(flagged)} of {len(payload['runs'])} steady-state windows flagged: "
              f"{', '.join(flagged)} (window_valid=false; do not report them as C-way steady state)",
              file=sys.stderr, flush=True)
    if failure is not None:
        print(f"probe_steady_state: run FAILED at {failure.label}; partial results in {args.out} (\"ok\": false)",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
