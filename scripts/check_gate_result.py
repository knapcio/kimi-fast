#!/usr/bin/env python3
"""Validates one speedbench JSON result for the Tier-3 gate (scripts/run_gate.sh).

A stage passes only on positive evidence in the JSON that speedbench wrote with `--out`, never on the process exit
status or on the absence of a failure message in its log:

  quick    every timed request completed (`requests` non-empty, every record `ok`, `summary.failed == 0`) and a
           structured quality guard ran: `guard.items` holds `guard.total` > 0 graded items, `--guard-total` of them
           when given, every item passed (`guard.passed == guard.total`) and none was truncated.
  load     every concurrency level ran requests and none failed; every request record is `ok`.
  longctx  `requests` is non-empty and every record is `ok`.

Prints one line `PASS: ...` or `FAIL: ...` and exits 0 or 1. A missing, unreadable or malformed file is a FAIL.
`--self-test` runs the validator against positive and negative fixtures.

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple


class Invalid(Exception):
    """The result does not show what the stage claims."""


def _int_field(obj: Dict[str, Any], key: str, where: str) -> int:
    val = obj.get(key)
    if not isinstance(val, int) or isinstance(val, bool):
        raise Invalid(f"{where}.{key} missing or not an integer ({val!r})")
    return val


def _check_requests(doc: Dict[str, Any]) -> int:
    reqs = doc.get("requests")
    if not isinstance(reqs, list) or not reqs:
        raise Invalid("no request records (`requests` missing or empty)")
    bad = [r for r in reqs if not isinstance(r, dict) or r.get("ok") is not True]
    if bad:
        first = bad[0].get("id", bad[0].get("context", "?")) if isinstance(bad[0], dict) else "?"
        raise Invalid(f"{len(bad)}/{len(reqs)} request records are not ok (first: {first})")
    return len(reqs)


def _check_guard(doc: Dict[str, Any], expected_total: Optional[int]) -> str:
    guard = doc.get("guard")
    if not isinstance(guard, dict):
        raise Invalid("no quality-guard result (`guard` missing): the guard did not run")
    items = guard.get("items")
    if not isinstance(items, list):
        raise Invalid("guard.items missing")
    total = _int_field(guard, "total", "guard")
    passed = _int_field(guard, "passed", "guard")
    truncated = _int_field(guard, "truncated", "guard")
    if total <= 0:
        raise Invalid("guard evaluated 0 items")
    if total != len(items):
        raise Invalid(f"guard.total {total} != {len(items)} guard items")
    if expected_total is not None and total != expected_total:
        raise Invalid(f"guard evaluated {total} items, expected {expected_total}")
    item_passed = sum(1 for it in items if isinstance(it, dict) and it.get("pass") is True)
    if item_passed != passed:
        raise Invalid(f"guard.passed {passed} != {item_passed} items marked pass")
    if passed != total:
        failed = [str(it.get("id")) for it in items if not (isinstance(it, dict) and it.get("pass") is True)]
        raise Invalid(f"quality guard {passed}/{total} passed (failed: {', '.join(failed[:8])})")
    if truncated:
        raise Invalid(f"quality guard {passed}/{total} passed but {truncated} item(s) were truncated")
    return f"quality guard {passed}/{total} passed, 0 truncated"


def validate(kind: str, path: str, guard_total: Optional[int] = None) -> str:
    """Returns a PASS detail string or raises Invalid."""
    if not os.path.isfile(path):
        raise Invalid(f"result file {path} was not written")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise Invalid(f"result file {path} is not valid JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise Invalid(f"result file {path} is not a JSON object")
    n_req = _check_requests(doc)
    if kind == "quick":
        summary = doc.get("summary")
        if not isinstance(summary, dict) or _int_field(summary, "failed", "summary") != 0:
            raise Invalid(f"summary.failed is not 0 ({summary.get('failed') if isinstance(summary, dict) else None!r})")
        return f"{n_req} requests ok; {_check_guard(doc, guard_total)}"
    if kind == "load":
        levels = doc.get("levels")
        if not isinstance(levels, list) or not levels:
            raise Invalid("no concurrency levels (`levels` missing or empty)")
        for lv in levels:
            if not isinstance(lv, dict):
                raise Invalid("malformed level record")
            if _int_field(lv, "requests", "level") <= 0:
                raise Invalid(f"level conc={lv.get('conc')} ran 0 requests")
            if _int_field(lv, "failed", "level") != 0:
                raise Invalid(f"level conc={lv.get('conc')}: {lv.get('failed')} failed requests")
        return f"{len(levels)} levels, {n_req} requests ok, 0 failed"
    if kind == "longctx":
        return f"{n_req} requests ok"
    raise Invalid(f"unknown result kind {kind!r}")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _fixture_quick(n_items: int = 30) -> Dict[str, Any]:
    items = [{"id": f"item-{i:02d}", "pass": True, "ok": True, "error": None} for i in range(n_items)]
    return {
        "summary": {"requests": 2, "failed": 0},
        "requests": [{"id": "r0", "ok": True}, {"id": "r1", "ok": True}],
        "guard": {"version": "speedbench-guard-v1", "items": items, "passed": n_items, "total": n_items,
                  "truncated": 0},
    }


def _self_test_cases() -> List[Tuple[str, str, Any, Optional[int], bool]]:
    """(name, kind, document or raw text or None for no file, guard_total, expect_pass)."""
    q_ok = _fixture_quick()
    no_guard = _fixture_quick()
    del no_guard["guard"]
    zero = _fixture_quick(0)
    one_fail = _fixture_quick()
    one_fail["guard"]["items"][3]["pass"] = False
    one_fail["guard"]["passed"] = 29
    lying = _fixture_quick()
    lying["guard"]["items"][3]["pass"] = False
    trunc = _fixture_quick()
    trunc["guard"]["truncated"] = 1
    short = _fixture_quick(12)
    req_fail = _fixture_quick()
    req_fail["requests"][1]["ok"] = False
    sum_fail = _fixture_quick()
    sum_fail["summary"]["failed"] = 1
    no_req = _fixture_quick()
    no_req["requests"] = []
    load_ok = {"levels": [{"conc": 1, "requests": 8, "failed": 0}, {"conc": 2, "requests": 10, "failed": 0}],
               "requests": [{"id": "a", "ok": True}]}
    load_fail = {"levels": [{"conc": 1, "requests": 8, "failed": 1}], "requests": [{"id": "a", "ok": True}]}
    load_empty = {"levels": [{"conc": 1, "requests": 0, "failed": 0}], "requests": [{"id": "a", "ok": True}]}
    lc_ok = {"requests": [{"context": 4096, "ok": True}]}
    return [
        ("quick with a 30/30 guard passes", "quick", q_ok, 30, True),
        ("quick without a guard result fails", "quick", no_guard, 30, False),
        ("quick with 0 guard items fails", "quick", zero, None, False),
        ("quick with a 29/30 guard fails", "quick", one_fail, 30, False),
        ("guard.passed inconsistent with items fails", "quick", lying, 30, False),
        ("a truncated guard item fails", "quick", trunc, 30, False),
        ("12 guard items when 30 are expected fails", "quick", short, 30, False),
        ("a failed timed request fails", "quick", req_fail, 30, False),
        ("summary.failed > 0 fails", "quick", sum_fail, 30, False),
        ("no request records fails", "quick", no_req, 30, False),
        ("missing result file fails", "quick", None, 30, False),
        ("unparseable result file fails", "quick", "throughput 31.2 tok/s\n", 30, False),
        ("load with every level clean passes", "load", load_ok, None, True),
        ("load with a failed request fails", "load", load_fail, None, False),
        ("load level with 0 requests fails", "load", load_empty, None, False),
        ("longctx with ok requests passes", "longctx", lc_ok, None, True),
        ("longctx without requests fails", "longctx", {"table": []}, None, False),
    ]


def run_self_test() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as td:
        for i, (name, kind, doc, guard_total, expect_pass) in enumerate(_self_test_cases()):
            path = os.path.join(td, f"case{i}.json")
            if isinstance(doc, str):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(doc)
            elif doc is not None:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(doc, f)
            try:
                detail, passed = validate(kind, path, guard_total), True
            except Invalid as exc:
                detail, passed = str(exc), False
            ok = passed == expect_pass
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f": got {'PASS' if passed else 'FAIL'} ({detail})"))
            if not ok:
                failures.append(name)
    if failures:
        print(f"[FAIL] check_gate_result self-test: {len(failures)} failure(s)")
        return 1
    print("[PASS] check_gate_result self-test")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a speedbench JSON result for the kimi-fast Tier-3 gate")
    ap.add_argument("kind", nargs="?", choices=("quick", "load", "longctx"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--guard-total", type=int, default=None, help="required number of graded guard items (quick)")
    ap.add_argument("--self-test", action="store_true", help="run the offline fixture self-test and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.kind or not args.path:
        ap.error("kind and path are required")
    try:
        print(f"PASS: {validate(args.kind, args.path, args.guard_total)}")
        return 0
    except Invalid as exc:
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
