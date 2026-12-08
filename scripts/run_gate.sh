#!/usr/bin/env bash
# Tier-3 Pre-Release Full Gate for kimi-fast
#
# Runs knapcio/speedbench (quick +, load C=1..8, longctx 4K..128K)
# plus an optional forced-decode / interleaved Tessera comparison hook.
#
# Configuration via environment variables:
#   KIMI_TEST_URL       Primary kimi-fast HTTP URL (default: http://127.0.0.1:8199)
#   SPEEDBENCH_DIR      Path to knapcio/speedbench checkout (default: ../speedbench)
#   GATE_OUT_DIR        Directory for gate logs & artifacts (default: build/gate-<utc>)
#   LOAD_CONC           Concurrency levels for speedbench load (default: 1,2,4,8)
#   LONGCTX_LIST        Context lengths for speedbench longctx (default: 4k,8k,16k,32k,64k,128k)
#   TESSERA_COMPARE_CMD Optional shell command for forced-decode Tessera parity check
#   TESSERA_URL         Optional Tessera reference endpoint for interleaved speedbench compare

set -euo pipefail

KIMI_TEST_URL="${KIMI_TEST_URL:-http://127.0.0.1:8199}"
SPEEDBENCH_DIR="${SPEEDBENCH_DIR:-../speedbench}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GATE_OUT_DIR="${GATE_OUT_DIR:-build/gate-${STAMP}}"
LOAD_CONC="${LOAD_CONC:-1,2,4,8}"
LONGCTX_LIST="${LONGCTX_LIST:-4k,8k,16k,32k,64k,128k}"
TESSERA_COMPARE_CMD="${TESSERA_COMPARE_CMD:-}"
TESSERA_URL="${TESSERA_URL:-}"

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

# 2. speedbench quick + quality guard
QUICK_ARGS=(--url "${KIMI_TEST_URL}" --mode quick --metrics)
if python3 -m speedbench run --help 2>&1 | grep -q -- '--quality-guard'; then
    QUICK_ARGS+=(--quality-guard)
    QUICK_LABEL="speedbench quick + quality-guard"
else
    QUICK_LABEL="speedbench quick (built-in guard check)"
fi
if run_stage "${QUICK_LABEL}" "${GATE_OUT_DIR}/quick.log" \
    python3 -m speedbench run "${QUICK_ARGS[@]}"; then
    if grep -qiE 'quality guard [0-9]+/[0-9]+ failed|guard .* fail' "${GATE_OUT_DIR}/quick.log"; then
        STATUS_QUICK="FAIL"
        GATE_RC=1
    else
        STATUS_QUICK="PASS"
    fi
else
    GATE_RC=1
fi

# 3. speedbench load (C=1,2,4,8)
if run_stage "speedbench load (conc=${LOAD_CONC})" "${GATE_OUT_DIR}/load.log" \
    python3 -m speedbench load --url "${KIMI_TEST_URL}" --conc "${LOAD_CONC}" --metrics; then
    STATUS_LOAD="PASS"
else
    GATE_RC=1
fi

# 4. speedbench longctx (4K..128K)
if run_stage "speedbench longctx (${LONGCTX_LIST})" "${GATE_OUT_DIR}/longctx.log" \
    python3 -m speedbench longctx --url "${KIMI_TEST_URL}" --contexts "${LONGCTX_LIST}" --metrics; then
    STATUS_LONGCTX="PASS"
else
    GATE_RC=1
fi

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
    if run_stage "Interleaved Tessera comparison (${TESSERA_URL})" "${GATE_OUT_DIR}/tessera_compare.log" \
        python3 -m speedbench compare \
            --arm "kimi-fast=${KIMI_TEST_URL}" \
            --arm "tessera=${TESSERA_URL}" \
            --mode quick --metrics; then
        STATUS_TESSERA="PASS"
    else
        STATUS_TESSERA="FAIL"
        GATE_RC=1
    fi
else
    echo ""
    echo "--- [GATE] Optional forced-decode Tessera comparison: SKIP (set TESSERA_COMPARE_CMD or TESSERA_URL to enable) ---"
fi

# 6. Summary table
SUMMARY_MD="${GATE_OUT_DIR}/gate_summary.md"
cat <<EOF | tee "${SUMMARY_MD}"

### Tier-3 Pre-Release Gate Summary (\`make gate\`)

| Stage | Status | Log |
| --- | :---: | --- |
| 1. \`speedbench quick --metrics\` | **${STATUS_QUICK}** | \`${GATE_OUT_DIR}/quick.log\` |
| 2. \`speedbench load --conc ${LOAD_CONC} --metrics\` | **${STATUS_LOAD}** | \`${GATE_OUT_DIR}/load.log\` |
| 3. \`speedbench longctx --contexts ${LONGCTX_LIST} --metrics\` | **${STATUS_LONGCTX}** | \`${GATE_OUT_DIR}/longctx.log\` |
| 4. Forced-decode / Tessera comparison (optional) | **${STATUS_TESSERA}** | \`${GATE_OUT_DIR}/tessera_compare.log\` |
EOF

exit "${GATE_RC}"
