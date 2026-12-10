#!/usr/bin/env bash
# Tier-3 Pre-Release Full Gate for kimi-fast
#
# Runs knapcio/speedbench (quick + 30-item quality guard, load C=1..8, longctx 4K..128K)
# plus an optional forced-decode / Tessera comparison hook.
#
# Every speedbench stage writes its JSON result with --out, and scripts/check_gate_result.py decides the stage
# status from that JSON: a stage whose result file is missing, unreadable or lacks the evidence (for quick: a
# structured guard result with GUARD_TOTAL graded items, all passed) is FAIL, whatever the process exit status.
# The gate exits 0 only when every required stage is PASS.
#
# Configuration via environment variables:
#   KIMI_TEST_URL       Primary kimi-fast HTTP URL (default: http://127.0.0.1:8199)
#   SPEEDBENCH_DIR      Path to knapcio/speedbench checkout (default: ../speedbench)
#   GATE_OUT_DIR        Directory for gate logs & artifacts (default: build/gate-<utc>)
#   LOAD_CONC           Concurrency levels for speedbench load (default: 1,2,4,8)
#   LONGCTX_LIST        Context lengths for speedbench longctx (default: 4k,8k,16k,32k,64k,128k)
#   GUARD_TOTAL         Number of graded quality-guard items required (default: 30, speedbench-guard-v1)
#   TESSERA_COMPARE_CMD Optional shell command for a forced-decode Tessera parity check (PASS/FAIL by exit status)
#   TESSERA_URL         Optional Tessera endpoint for an interleaved speedbench quick speed comparison
#                       (informational: it has no pass criterion and never makes the gate PASS)
#
# `bash scripts/run_gate.sh --self-test` runs the gate end to end against a stub server and a stub speedbench
# (no cluster needed) and checks that missing or incomplete quality evidence fails the gate.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------------------------------------------
self_test() {
    local tmp port srv_pid rc failures=0
    tmp="$(mktemp -d)"
    mkdir -p "${tmp}/www" "${tmp}/sb/speedbench"
    echo ok > "${tmp}/www/health"
    : > "${tmp}/sb/speedbench/__init__.py"
    cat > "${tmp}/sb/speedbench/__main__.py" <<'PY'
# Stub speedbench: FAKE_SB_MODE = ok | noguard | badjson | noflag | zeroguard
import json, os, sys
mode = os.environ.get("FAKE_SB_MODE", "ok")
args = sys.argv[1:]
if "--help" in args:
    print("usage: speedbench run [--url URL] [--mode MODE] [--metrics] [--out OUT]")
    if mode != "noflag":
        print("  --quality-guard  run the 30 exact-answer guard items")
    sys.exit(0)
out = args[args.index("--out") + 1] if "--out" in args else None
cmd = args[0] if args else ""
print("throughput 31.2 tok/s")
if cmd == "run":
    if mode == "badjson":
        open(out, "w").write("throughput 31.2 tok/s\n")
        sys.exit(0)
    n = 0 if mode == "zeroguard" else 30
    doc = {"summary": {"requests": 2, "failed": 0}, "requests": [{"id": "a", "ok": True}, {"id": "b", "ok": True}]}
    if mode not in ("noguard", "noflag") and "--quality-guard" in args:
        doc["guard"] = {"version": "speedbench-guard-v1", "passed": n, "total": n, "truncated": 0,
                        "items": [{"id": "g%d" % i, "pass": True} for i in range(n)]}
        print("A: quality guard %d/%d passed" % (n, n))
    json.dump(doc, open(out, "w"))
elif cmd == "load":
    json.dump({"levels": [{"conc": 1, "requests": 4, "failed": 0}], "requests": [{"id": "a", "ok": True}]},
              open(out, "w"))
elif cmd == "longctx":
    json.dump({"requests": [{"context": 4096, "ok": True}]}, open(out, "w"))
PY
    port="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
    python3 -m http.server --bind 127.0.0.1 --directory "${tmp}/www" "${port}" >/dev/null 2>&1 &
    srv_pid=$!
    trap 'kill "${srv_pid}" 2>/dev/null || true; wait "${srv_pid}" 2>/dev/null || true; rm -rf "${tmp}"' RETURN
    for _ in $(seq 1 50); do
        curl -fsS --max-time 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && break
        sleep 0.1
    done

    run_case() {  # name, FAKE_SB_MODE, expected rc (0 or nonzero), expected quick status
        local name="$1" mode="$2" want_rc="$3" want_quick="$4" out="${tmp}/out-$2"
        set +e
        FAKE_SB_MODE="${mode}" KIMI_TEST_URL="http://127.0.0.1:${port}" SPEEDBENCH_DIR="${tmp}/sb" \
            GATE_OUT_DIR="${out}" LOAD_CONC=1 LONGCTX_LIST=4k TESSERA_COMPARE_CMD="" TESSERA_URL="" \
            bash "${SCRIPT_DIR}/run_gate.sh" >"${tmp}/gate-${mode}.log" 2>&1
        rc=$?
        set -e
        local ok=1
        if [ "${want_rc}" = "0" ] && [ "${rc}" -ne 0 ]; then ok=0; fi
        if [ "${want_rc}" != "0" ] && [ "${rc}" -eq 0 ]; then ok=0; fi
        if ! grep -q "speedbench quick.*\*\*${want_quick}\*\*" "${out}/gate_summary.md" 2>/dev/null; then ok=0; fi
        if [ "${ok}" = "1" ]; then
            echo "[PASS] ${name} (gate rc=${rc}, quick ${want_quick})"
        else
            echo "[FAIL] ${name}: gate rc=${rc}, expected quick ${want_quick}"
            sed 's/^/    /' "${tmp}/gate-${mode}.log"
            failures=$((failures + 1))
        fi
    }

    if ! python3 "${SCRIPT_DIR}/check_gate_result.py" --self-test; then failures=$((failures + 1)); fi
    run_case "complete 30/30 guard result: gate passes" ok 0 PASS
    run_case "quick run without a guard result: gate fails" noguard 1 FAIL
    run_case "speedbench without --quality-guard: gate fails" noflag 1 FAIL
    run_case "unparseable quick result: gate fails" badjson 1 FAIL
    run_case "guard with 0 graded items: gate fails" zeroguard 1 FAIL
    if [ "${failures}" -ne 0 ]; then
        echo "[FAIL] run_gate self-test: ${failures} failure(s)"
        return 1
    fi
    echo "[PASS] run_gate self-test"
}

if [ "${1:-}" = "--self-test" ]; then
    self_test
    exit $?
fi

KIMI_TEST_URL="${KIMI_TEST_URL:-http://127.0.0.1:8199}"
SPEEDBENCH_DIR="${SPEEDBENCH_DIR:-../speedbench}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GATE_OUT_DIR="${GATE_OUT_DIR:-build/gate-${STAMP}}"
LOAD_CONC="${LOAD_CONC:-1,2,4,8}"
LONGCTX_LIST="${LONGCTX_LIST:-4k,8k,16k,32k,64k,128k}"
GUARD_TOTAL="${GUARD_TOTAL:-30}"
TESSERA_COMPARE_CMD="${TESSERA_COMPARE_CMD:-}"
TESSERA_URL="${TESSERA_URL:-}"
CHECK_RESULT=(python3 "${SCRIPT_DIR}/check_gate_result.py")

mkdir -p "${GATE_OUT_DIR}"

if [ -d "${SPEEDBENCH_DIR}" ]; then
    export PYTHONPATH="${SPEEDBENCH_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
fi

echo "=== kimi-fast Tier-3 Pre-Release Gate ==="
echo "URL:          ${KIMI_TEST_URL}"
echo "Output dir:   ${GATE_OUT_DIR}"
echo "Load conc:    ${LOAD_CONC}"
echo "Longctx list: ${LONGCTX_LIST}"

# 1. Preflight checks
if ! curl -fsS --max-time 5 "${KIMI_TEST_URL%/}/health" >/dev/null; then
    echo "[ERROR] Server is not reachable at ${KIMI_TEST_URL%/}/health" >&2
    exit 1
fi

if ! python3 -c "import speedbench" 2>/dev/null; then
    echo "[ERROR] Python module 'speedbench' not found." >&2
    echo "        Clone https://github.com/knapcio/speedbench and set SPEEDBENCH_DIR=/path/to/speedbench" >&2
    exit 1
fi

STATUS_QUICK="FAIL"
STATUS_LOAD="FAIL"
STATUS_LONGCTX="FAIL"
STATUS_TESSERA="SKIP"
DETAIL_QUICK=""
DETAIL_LOAD=""
DETAIL_LONGCTX=""
LABEL_TESSERA="Forced-decode Tessera comparison (optional, TESSERA_COMPARE_CMD)"
GATE_RC=0

run_stage() {
    local name="$1"
    local log_file="$2"
    shift 2
    echo ""
    echo "--- [GATE] ${name} ---"
    echo "+ $*"
    if "$@" 2>&1 | tee "${log_file}"; then
        return 0
    else
        return 1
    fi
}

# Runs a speedbench stage, then validates its JSON. Sets STATUS_<VAR> / DETAIL_<VAR>.
gate_stage() {
    local var="$1" kind="$2" label="$3" json="$4"
    shift 4
    local verdict
    rm -f "${json}"
    if ! run_stage "${label}" "${GATE_OUT_DIR}/${kind}.log" "$@"; then
        printf -v "STATUS_${var}" '%s' "FAIL"
        printf -v "DETAIL_${var}" '%s' "speedbench exited non-zero"
        GATE_RC=1
        return
    fi
    if verdict="$("${CHECK_RESULT[@]}" "${kind}" "${json}" --guard-total "${GUARD_TOTAL}")"; then
        printf -v "STATUS_${var}" '%s' "PASS"
    else
        printf -v "STATUS_${var}" '%s' "FAIL"
        GATE_RC=1
    fi
    echo "[GATE] ${kind}: ${verdict}"
    printf -v "DETAIL_${var}" '%s' "${verdict#*: }"
}

# 2. speedbench quick + quality guard. A speedbench without --quality-guard cannot produce the guard result.
if python3 -m speedbench run --help 2>&1 | grep -q -- '--quality-guard'; then
    gate_stage QUICK quick "speedbench quick + quality-guard" "${GATE_OUT_DIR}/quick.json" \
        python3 -m speedbench run --url "${KIMI_TEST_URL}" --mode quick --metrics --quality-guard \
        --out "${GATE_OUT_DIR}/quick.json"
else
    echo ""
    echo "--- [GATE] speedbench quick: FAIL (this speedbench has no --quality-guard, so no quality result) ---"
    DETAIL_QUICK="speedbench has no --quality-guard option: no quality result"
    GATE_RC=1
fi

# 3. speedbench load (C=1,2,4,8)
gate_stage LOAD load "speedbench load (conc=${LOAD_CONC})" "${GATE_OUT_DIR}/load.json" \
    python3 -m speedbench load --url "${KIMI_TEST_URL}" --conc "${LOAD_CONC}" --metrics \
    --out "${GATE_OUT_DIR}/load.json"

# 4. speedbench longctx (4K..128K)
gate_stage LONGCTX longctx "speedbench longctx (${LONGCTX_LIST})" "${GATE_OUT_DIR}/longctx.json" \
    python3 -m speedbench longctx --url "${KIMI_TEST_URL}" --contexts "${LONGCTX_LIST}" --metrics \
    --out "${GATE_OUT_DIR}/longctx.json"

# 5. Optional forced-decode / reference Tessera comparison hook
if [ -n "${TESSERA_COMPARE_CMD}" ]; then
    if run_stage "Forced-decode Tessera comparison" "${GATE_OUT_DIR}/tessera_compare.log" \
        bash -c "${TESSERA_COMPARE_CMD}"; then
        STATUS_TESSERA="PASS"
    else
        STATUS_TESSERA="FAIL"
        GATE_RC=1
    fi
elif [ -n "${TESSERA_URL}" ]; then
    # A speed comparison of two arms on the quick workload: it compares no tokens or logits.
    LABEL_TESSERA="Interleaved speedbench quick vs Tessera (speed only, no pass criterion)"
    if run_stage "Interleaved Tessera speed comparison (${TESSERA_URL})" "${GATE_OUT_DIR}/tessera_compare.log" \
        python3 -m speedbench compare \
            --arm "kimi-fast=${KIMI_TEST_URL}" \
            --arm "tessera=${TESSERA_URL}" \
            --mode quick --metrics; then
        STATUS_TESSERA="INFO"
    else
        STATUS_TESSERA="FAIL"
        GATE_RC=1
    fi
else
    echo ""
    echo "--- [GATE] Optional forced-decode Tessera comparison: SKIP (set TESSERA_COMPARE_CMD or TESSERA_URL to enable) ---"
fi

if [ "${GATE_RC}" -eq 0 ]; then
    VERDICT="PASS (quick + guard, load and longctx validated from their JSON results)"
else
    VERDICT="FAIL"
fi

# 6. Summary table
SUMMARY_MD="${GATE_OUT_DIR}/gate_summary.md"
cat <<EOF | tee "${SUMMARY_MD}"

### Tier-3 Pre-Release Gate Summary (\`make gate\`)

| Stage | Status | Evidence | Log |
| --- | :---: | --- | --- |
| 1. \`speedbench quick --metrics --quality-guard\` | **${STATUS_QUICK}** | ${DETAIL_QUICK} | \`${GATE_OUT_DIR}/quick.log\` |
| 2. \`speedbench load --conc ${LOAD_CONC} --metrics\` | **${STATUS_LOAD}** | ${DETAIL_LOAD} | \`${GATE_OUT_DIR}/load.log\` |
| 3. \`speedbench longctx --contexts ${LONGCTX_LIST} --metrics\` | **${STATUS_LONGCTX}** | ${DETAIL_LONGCTX} | \`${GATE_OUT_DIR}/longctx.log\` |
| 4. ${LABEL_TESSERA} | **${STATUS_TESSERA}** | | \`${GATE_OUT_DIR}/tessera_compare.log\` |

Load and longctx PASS mean every request completed; neither stage has a speed threshold.

**Result: ${VERDICT}**
EOF

exit "${GATE_RC}"
