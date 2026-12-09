#!/usr/bin/env bash
# cluster_6x.sh — start, stop and inspect a 6-rank kimi-fast cluster from one admin machine over SSH.
#
# Usage:
#   scripts/cluster_6x.sh [--config FILE] [--dry-run] <command> [args]
#
# Commands:
#   start [--turbo]     Pre-flight all 6 nodes, launch rank 0..5, wait for rank 0 /health_generate.
#                       On a failed launch or readiness timeout it stops the ranks this launch started.
#   stop                Stop the watchdog and kimi-serve of every rank (SIGTERM, then SIGKILL).
#   status              Per-rank pid / watchdog / MemAvailable, plus rank-0 /health.
#   logs [RANK] [N]     Last N lines (default 40) of one rank's log, or of every rank.
#   help                This text.
#
# Exit status: 0 on success. start: non-zero if pre-flight, launch or readiness fails. stop: non-zero
# if a process could not be stopped (its pid file is kept). status: non-zero unless all 6 ranks run
# and rank 0 /health returns 200. logs: non-zero if a node is unreachable or a log is missing.
#
# Options:
#   --config FILE       Read CLUSTER_* settings from FILE: one NAME=value or NAME=(word ...) per line,
#                       '#' comments. Values may be quoted but may not contain $, `, \, globs or braces;
#                       the file is parsed, not executed.
#   --dry-run           Validate the settings and print what would run on each node (no SSH).
#   --turbo             Same as CLUSTER_TURBO=1, overriding --config (opt-in lossy mode; all 6 ranks).
#
# Every setting is a CLUSTER_* variable, from the environment or --config FILE (the file wins). The
# defaults below are documentation examples only (node-0..node-5, RFC 5737 addresses): replace them.
#
#   CLUSTER_HOSTS         6 distinct SSH targets in rank order, space-separated (default: node-0 ... node-5).
#                         Use ~/.ssh/config Host entries (User, IdentityFile, ProxyJump) for login details.
#   CLUSTER_PEERS         Rank-ordered IPv4:port list for --peers; entry r must be an address of the host
#                         that runs rank r on the RoCE fabric (default: 198.51.100.1..6:29500, rail 0).
#   CLUSTER_VERBS         --verbs <ib_dev>:<gid_idx> pairs (default: rocep1s0f0:3,roceP2p1s0f0:3).
#   CLUSTER_SERVE_BIN     kimi-serve path on every node     (default: ~/kimi-fast/kimi-serve)
#   CLUSTER_LIB           libkimi_fast.so path on every node (default: ~/kimi-fast/libkimi_fast.so)
#   CLUSTER_MODEL_DIR     target weights  (default: ~/models/Kimi-K3.1-Pro-exlr8-k1p5)
#   CLUSTER_DRAFT_DIR     DSpark drafter  (default: ~/models/Kimi-K3.1-Pro-DSpark; empty = no drafter)
#   CLUSTER_REQUIRE_PACK  1 = refuse to start unless every rank has its pack_v6 shard rank<r>.kimi
#                         (default: 1, the reference boot path); 0 = allow the safetensors fallback.
#   CLUSTER_HTTP_HOST     rank-0 HTTP bind address (default: 127.0.0.1)
#   CLUSTER_PORT          rank-0 HTTP port         (default: 8199)
#   CLUSTER_MAX_MODEL_LEN / CLUSTER_KV_TOKENS / CLUSTER_MAX_BATCH_ROWS / CLUSTER_SPEC_LEN
#                         serving profile (default: 1048576 / 2097152 / 4096 / 8, the v1.3.0 reference)
#   CLUSTER_TURBO         1 = pass --turbo to every rank (default: 0)
#   CLUSTER_EXTRA_ARGS    bash array (--config only) of extra kimi-serve arguments for every rank
#                         (default: none), e.g. CLUSTER_EXTRA_ARGS=(--nvme-cache-dir /var/cache/kimi-nvme)
#   CLUSTER_ENV           bash array (--config only) of VAR=value words set for kimi-serve via env(1)
#                         (default: none; the reference runs used no engine environment overrides)
#   CLUSTER_RUN_DIR       private per-user remote directory for pid and log files, created with mode 700
#                         (default: ~/.cache/kimi-fast-cluster; it must be owned by the SSH user)
#   CLUSTER_MEM_FLOOR_MIB watchdog: stop the rank if MemAvailable falls below this (default: 1500)
#   CLUSTER_MIN_FREE_GIB  pre-flight: refuse to start below this MemAvailable (default: 100)
#   CLUSTER_HEALTH_TIMEOUT seconds (elapsed) to wait for rank 0 to become healthy (default: 300)
#   CLUSTER_STOP_TIMEOUT  seconds between SIGTERM and SIGKILL on stop (default: 10)
#   CLUSTER_SSH           ssh command, whitespace-separated or a bash array in --config
#                         (default: ssh -o BatchMode=yes -o ConnectTimeout=10)
#
# Remote paths may start with "~/"; they expand to the remote user's $HOME. The remote side needs Linux
# (/proc), bash, coreutils, util-linux setsid, awk, grep, sha256sum and curl. Ranks 1..5 bind no HTTP port.

set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
SCRIPT_PATH="$0"

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die() { echo "$SCRIPT_NAME: $*" >&2; exit 1; }

RANKS="0 1 2 3 4 5"
SETTINGS="CLUSTER_HOSTS CLUSTER_PEERS CLUSTER_VERBS CLUSTER_SERVE_BIN CLUSTER_LIB CLUSTER_MODEL_DIR
  CLUSTER_DRAFT_DIR CLUSTER_REQUIRE_PACK CLUSTER_HTTP_HOST CLUSTER_PORT CLUSTER_MAX_MODEL_LEN CLUSTER_KV_TOKENS
  CLUSTER_MAX_BATCH_ROWS CLUSTER_SPEC_LEN CLUSTER_TURBO CLUSTER_EXTRA_ARGS CLUSTER_ENV CLUSTER_RUN_DIR
  CLUSTER_MEM_FLOOR_MIB CLUSTER_MIN_FREE_GIB CLUSTER_HEALTH_TIMEOUT CLUSTER_STOP_TIMEOUT CLUSTER_SSH"

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------
DRY_RUN=0
TURBO_FLAG=0
CONFIG_FILE=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) [[ $# -ge 2 ]] || die "--config needs a file"; CONFIG_FILE="$2"; shift 2 ;;
    --config=*) CONFIG_FILE="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --turbo) TURBO_FLAG=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}

# ---------------------------------------------------------------------------------------------------------
# Config file: parsed line by line. A line is accepted only if it is a plain assignment to a known
# CLUSTER_* name whose value consists of single-quoted strings, double-quoted strings without $ ` \,
# and bare words from [A-Za-z0-9_./:,@%+=-]. Such a line has no expansion, substitution or glob, so
# evaluating it only performs the assignment.
# ---------------------------------------------------------------------------------------------------------
CFG_SQ="'[^']*'"
CFG_DQ='"[^"$`\\]*"'
CFG_BW='[A-Za-z0-9_./:,@%+=-]+'
CFG_TOK="(${CFG_SQ}|${CFG_DQ}|${CFG_BW})+"
CFG_TAIL='([[:space:]]+(#.*)?)?$'
CFG_SCALAR_RE="^(CLUSTER_[A-Z0-9_]+)=(${CFG_TOK})?${CFG_TAIL}"
CFG_ARRAY_RE="^(CLUSTER_[A-Z0-9_]+)=[(]([[:space:]]*${CFG_TOK})*[[:space:]]*[)]${CFG_TAIL}"

is_setting() { case " $(echo $SETTINGS) " in *" $1 "*) return 0 ;; esac; return 1; }

load_config() {
  local file="$1" line n=0 name
  [[ -f "$file" && -r "$file" ]] || die "config file not readable: $file"
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ $CFG_SCALAR_RE ]] || [[ "$line" =~ $CFG_ARRAY_RE ]]; then
      name="${BASH_REMATCH[1]}"
      is_setting "$name" || die "$file:$n: unknown setting '$name'"
      eval "$line"
    else
      die "$file:$n: expected NAME=value or NAME=(word ...) with a known CLUSTER_* name and no \$, \`, \\, globs or braces"
    fi
  done <"$file"
}

if [[ -n "$CONFIG_FILE" ]]; then load_config "$CONFIG_FILE"; fi

# Copy setting $1 into the array REPLY_ARR. A bash array is copied as is; a scalar is split on
# whitespace (no globbing) only if $2 is "split", otherwise a non-empty scalar is an error.
get_array() {
  local name="$1" mode="${2:-strict}" decl words
  REPLY_ARR=()
  decl="$(declare -p "$name" 2>/dev/null || true)"
  case "$decl" in
    "declare -a"*) eval "REPLY_ARR=(\${${name}[@]+\"\${${name}[@]}\"})" ;;
    "") ;;
    *)
      if [[ -n "${!name}" ]]; then
        [[ "$mode" == split ]] || die "$name must be a bash array in --config, e.g. $name=(word1 word2)"
        read -r -a words <<<"${!name}"
        REPLY_ARR=(${words[@]+"${words[@]}"})
      fi
      ;;
  esac
}

CLUSTER_PEERS="${CLUSTER_PEERS:-198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500,198.51.100.5:29500,198.51.100.6:29500}"
CLUSTER_VERBS="${CLUSTER_VERBS:-rocep1s0f0:3,roceP2p1s0f0:3}"
CLUSTER_SERVE_BIN="${CLUSTER_SERVE_BIN:-~/kimi-fast/kimi-serve}"
CLUSTER_LIB="${CLUSTER_LIB:-~/kimi-fast/libkimi_fast.so}"
CLUSTER_MODEL_DIR="${CLUSTER_MODEL_DIR:-~/models/Kimi-K3.1-Pro-exlr8-k1p5}"
CLUSTER_DRAFT_DIR="${CLUSTER_DRAFT_DIR-~/models/Kimi-K3.1-Pro-DSpark}"
CLUSTER_REQUIRE_PACK="${CLUSTER_REQUIRE_PACK:-1}"
CLUSTER_HTTP_HOST="${CLUSTER_HTTP_HOST:-127.0.0.1}"
CLUSTER_PORT="${CLUSTER_PORT:-8199}"
CLUSTER_MAX_MODEL_LEN="${CLUSTER_MAX_MODEL_LEN:-1048576}"
CLUSTER_KV_TOKENS="${CLUSTER_KV_TOKENS:-2097152}"
CLUSTER_MAX_BATCH_ROWS="${CLUSTER_MAX_BATCH_ROWS:-4096}"
CLUSTER_SPEC_LEN="${CLUSTER_SPEC_LEN:-8}"
CLUSTER_TURBO="${CLUSTER_TURBO:-0}"
if [[ "$TURBO_FLAG" == 1 ]]; then CLUSTER_TURBO=1; fi   # the command-line flag wins over --config
CLUSTER_RUN_DIR="${CLUSTER_RUN_DIR:-~/.cache/kimi-fast-cluster}"
CLUSTER_MEM_FLOOR_MIB="${CLUSTER_MEM_FLOOR_MIB:-1500}"
CLUSTER_MIN_FREE_GIB="${CLUSTER_MIN_FREE_GIB:-100}"
CLUSTER_HEALTH_TIMEOUT="${CLUSTER_HEALTH_TIMEOUT:-300}"
CLUSTER_STOP_TIMEOUT="${CLUSTER_STOP_TIMEOUT:-10}"
if ! declare -p CLUSTER_HOSTS >/dev/null 2>&1; then CLUSTER_HOSTS="node-0 node-1 node-2 node-3 node-4 node-5"; fi
if ! declare -p CLUSTER_SSH >/dev/null 2>&1; then CLUSTER_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi

get_array CLUSTER_HOSTS split; HOSTS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
IFS=',' read -r -a PEER_LIST <<<"$CLUSTER_PEERS"
get_array CLUSTER_SSH split;   SSH_CMD=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array CLUSTER_EXTRA_ARGS;  EXTRA_ARGS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array CLUSTER_ENV;         ENV_WORDS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})

STOP_HINT="$SCRIPT_PATH"
if [[ -n "$CONFIG_FILE" ]]; then STOP_HINT+=" --config $(printf '%q' "$CONFIG_FILE")"; fi
STOP_HINT+=" stop"

# ---------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------
valid_ipv4() {
  local ip="$1" o
  [[ "$ip" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]] || return 1
  for o in ${ip//./ }; do
    [[ "$o" =~ ^(0|[1-9][0-9]{0,2})$ ]] || return 1   # no leading zeros (often read as octal)
    (( o <= 255 )) || return 1
  done
}
valid_port() { [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )); }
valid_uint() { [[ "$1" =~ ^(0|[1-9][0-9]{0,9})$ ]]; }

validate_config() {
  local i j p n nl=$'\n'
  [[ ${#HOSTS[@]} -eq 6 ]] || die "CLUSTER_HOSTS must list exactly 6 hosts (got ${#HOSTS[@]})"
  for i in $RANKS; do
    [[ "${HOSTS[$i]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "CLUSTER_HOSTS entry $i is not a host name: '${HOSTS[$i]}'"
    for ((j = 0; j < i; j++)); do
      [[ "${HOSTS[$i]}" != "${HOSTS[$j]}" ]] || die "CLUSTER_HOSTS lists '${HOSTS[$i]}' twice (ranks $j and $i)"
    done
  done
  [[ ${#PEER_LIST[@]} -eq 6 ]] || die "CLUSTER_PEERS must list exactly 6 IPv4:port entries (got ${#PEER_LIST[@]})"
  for i in $RANKS; do
    p="${PEER_LIST[$i]}"
    [[ "$p" == *:* ]] && valid_ipv4 "${p%:*}" && valid_port "${p##*:}" \
      || die "CLUSTER_PEERS entry $i is not IPv4:port (octets 0..255, port 1..65535): '$p'"
    for ((j = 0; j < i; j++)); do
      [[ "$p" != "${PEER_LIST[$j]}" ]] || die "CLUSTER_PEERS lists '$p' twice (ranks $j and $i)"
    done
  done
  [[ "$CLUSTER_VERBS" =~ ^[A-Za-z0-9_]+:[0-9]+(,[A-Za-z0-9_]+:[0-9]+)*$ ]] \
    || die "CLUSTER_VERBS must be <ib_dev>:<gid_idx>[,<ib_dev>:<gid_idx>...] (got '$CLUSTER_VERBS')"
  valid_ipv4 "$CLUSTER_HTTP_HOST" || [[ "$CLUSTER_HTTP_HOST" == localhost ]] \
    || die "CLUSTER_HTTP_HOST must be an IPv4 address (got '$CLUSTER_HTTP_HOST')"
  valid_port "$CLUSTER_PORT" || die "CLUSTER_PORT must be 1..65535 (got '$CLUSTER_PORT')"
  [[ "$CLUSTER_TURBO" == 0 || "$CLUSTER_TURBO" == 1 ]] || die "CLUSTER_TURBO must be 0 or 1"
  [[ "$CLUSTER_REQUIRE_PACK" == 0 || "$CLUSTER_REQUIRE_PACK" == 1 ]] || die "CLUSTER_REQUIRE_PACK must be 0 or 1"
  for n in CLUSTER_MAX_MODEL_LEN CLUSTER_KV_TOKENS CLUSTER_MAX_BATCH_ROWS CLUSTER_SPEC_LEN \
           CLUSTER_MEM_FLOOR_MIB CLUSTER_MIN_FREE_GIB CLUSTER_HEALTH_TIMEOUT CLUSTER_STOP_TIMEOUT; do
    valid_uint "${!n}" || die "$n must be a decimal integer without leading zeros (got '${!n}')"
  done
  (( CLUSTER_HEALTH_TIMEOUT >= 1 && CLUSTER_STOP_TIMEOUT >= 1 )) || die "CLUSTER_HEALTH_TIMEOUT and CLUSTER_STOP_TIMEOUT must be >= 1"
  for n in CLUSTER_SERVE_BIN CLUSTER_LIB CLUSTER_MODEL_DIR CLUSTER_RUN_DIR; do
    [[ -n "${!n}" ]] || die "$n must not be empty"
  done
  for n in CLUSTER_SERVE_BIN CLUSTER_LIB CLUSTER_MODEL_DIR CLUSTER_DRAFT_DIR CLUSTER_RUN_DIR; do
    [[ "${!n}" != *"$nl"* ]] || die "$n must not contain a newline"
  done
  for p in ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}; do
    [[ "$p" =~ ^[A-Za-z_][A-Za-z0-9_]*= && "$p" != *"$nl"* ]] || die "CLUSTER_ENV entry is not VAR=value: '$p'"
  done
  for p in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    [[ "$p" != *"$nl"* ]] || die "CLUSTER_EXTRA_ARGS entries must not contain a newline"
  done
  [[ ${#SSH_CMD[@]} -ge 1 ]] || die "CLUSTER_SSH must not be empty"
}

# ---------------------------------------------------------------------------------------------------------
# Remote execution: the script body travels on stdin, arguments are shell-quoted, so nothing is re-parsed.
# ---------------------------------------------------------------------------------------------------------
remote() {  # remote <host> <script> [args...]
  local host="$1" script="$2"; shift 2
  local qargs=""
  if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
  "${SSH_CMD[@]}" "$host" "bash -s -- $qargs" <<<"$script"
}

WORK=""
make_work_dir() {
  [[ -n "$WORK" ]] && return 0
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/kimi-cluster.XXXXXX")" || die "cannot create a local temporary directory"
  trap 'rm -rf "$WORK"' EXIT
}

# fanout FUNC: run "FUNC <rank>" for all 6 ranks in parallel. Output of rank r goes to $WORK/FUNC.r,
# its exit status to FAN_RC[r] (255 = ssh could not reach the node).
FAN_RC=()
fanout() {
  local f="$1" idx pids=()
  make_work_dir
  for idx in $RANKS; do
    "$f" "$idx" >"$WORK/$f.$idx" 2>&1 &
    pids+=($!)
  done
  for idx in $RANKS; do
    if wait "${pids[$idx]}"; then FAN_RC[$idx]=0; else FAN_RC[$idx]=$?; fi
  done
}

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

# Print the output of fanout FUNC for rank r, prefixed with the rank, to stderr.
show_rank_output() {
  local f="$1" idx="$2" line
  if [[ "${FAN_RC[$idx]}" == 255 ]]; then echo "$(rank_label "$idx"): unreachable (ssh exit 255)" >&2; fi
  while IFS= read -r line; do echo "$(rank_label "$idx"): $line" >&2; done <"$WORK/$f.$idx"
}

# Common prelude of every remote script. Expects RUN_DIR_IN and RANK.
# Pid files hold "<pid> <start time in clock ticks>" and, on line 2, an argument that must appear in the
# process's argv (kimi-serve: its path; watchdog: its tag). A pid is signalled only if the process
# still has the recorded start time and that argument, so a reused pid is never signalled.
PRELUDE='
set -u
HOST_S="$(hostname -s 2>/dev/null || hostname)"
fail() { echo "FAIL $HOST_S: $*"; exit 1; }
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
PID_FILE="$RUN_DIR/rank$RANK.pid"
WD_FILE="$RUN_DIR/rank$RANK-watchdog.pid"
LOG="$RUN_DIR/rank$RANK.log"
WD_TAG="kimi-fast-watchdog-rank$RANK"
avail_mib() { awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo; }
# run_dir_ok: 0 = usable, 1 = missing. A directory that is a symlink, owned by another user, or
# accessible to group/other aborts: pid files there could have been planted.
run_dir_ok() {
  local mode
  if [ ! -e "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ]; then return 1; fi
  if [ -L "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ] || [ ! -O "$RUN_DIR" ]; then
    fail "run directory $RUN_DIR must be a directory owned by $(id -un), not a symlink (set CLUSTER_RUN_DIR)"
  fi
  mode="$(stat -c %a "$RUN_DIR")" || fail "cannot stat $RUN_DIR"
  [ $((8#$mode & 8#077)) -eq 0 ] || fail "run directory $RUN_DIR has mode $mode; it must be private (chmod 700 it or set CLUSTER_RUN_DIR)"
  return 0
}
make_run_dir() {
  run_dir_ok && return 0
  mkdir -p "$(dirname "$RUN_DIR")" && mkdir -m 700 "$RUN_DIR" 2>/dev/null || [ -d "$RUN_DIR" ] || fail "cannot create $RUN_DIR"
  run_dir_ok || fail "cannot create $RUN_DIR"
}
# proc_start PID: start time (clock ticks since boot) of a live, non-zombie process.
proc_start() {
  local s f
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*) }"
  read -r -a f <<<"$s"
  [ "${#f[@]}" -ge 20 ] && [ "${f[0]}" != Z ] || return 1
  printf "%s\n" "${f[19]}"
}
proc_arg0() { { tr "\0" "\n" <"/proc/$1/cmdline" | head -n 1; } 2>/dev/null; }
proc_has_arg() { { tr "\0" "\n" <"/proc/$1/cmdline" | grep -Fxq -- "$2"; } 2>/dev/null; }
same_proc() {  # same_proc PID START TAG
  local st
  st="$(proc_start "$1")" || return 1
  [ "$st" = "$2" ] && proc_has_arg "$1" "$3"
}
# read_pidfile FILE: 0 = valid (PF_PID PF_START PF_TAG set), 1 = missing, 2 = malformed.
read_pidfile() {
  PF_PID=""; PF_START=""; PF_TAG=""
  if [ ! -e "$1" ] && [ ! -L "$1" ]; then return 1; fi
  [ -f "$1" ] && [ ! -L "$1" ] || return 2
  { IFS=" " read -r PF_PID PF_START && IFS= read -r PF_TAG; } <"$1" || return 2
  [[ "$PF_PID" =~ ^[1-9][0-9]{0,9}$ ]] && [[ "$PF_START" =~ ^[0-9]{1,20}$ ]] && [ -n "$PF_TAG" ] || return 2
  return 0
}
write_pidfile() {  # write_pidfile FILE PID START TAG (atomic rename inside the private run dir)
  local tmp
  tmp="$(mktemp "$RUN_DIR/.pid.XXXXXX")" || return 1
  printf "%s %s\n%s\n" "$2" "$3" "$4" >"$tmp" && mv -f "$tmp" "$1" || { rm -f "$tmp"; return 1; }
}
# pid_state FILE: sets PSTATE to running|stale|none|invalid and PF_* to the file contents.
pid_state() {
  local rc=0
  read_pidfile "$1" || rc=$?
  case "$rc" in
    1) PSTATE=none ;;
    2) PSTATE=invalid ;;
    *) if same_proc "$PF_PID" "$PF_START" "$PF_TAG"; then PSTATE=running; else PSTATE=stale; fi ;;
  esac
}
# signal_wait PID START TAG SIG SECONDS: 0 = gone, 1 = still running at the deadline, 2 = kill failed.
signal_wait() {
  local end
  same_proc "$1" "$2" "$3" || return 0
  if ! kill -s "$4" "$1" 2>/dev/null; then
    same_proc "$1" "$2" "$3" || return 0
    return 2
  fi
  end=$((SECONDS + $5))
  while same_proc "$1" "$2" "$3"; do
    [ "$SECONDS" -lt "$end" ] || return 1
    sleep 0.2
  done
  return 0
}
# stop_one FILE WHAT TIMEOUT: stop the verified process of a pid file; keep the file on failure.
stop_one() {
  local f="$1" what="$2" rc
  pid_state "$f"
  case "$PSTATE" in
    none) return 0 ;;
    invalid) echo "ERROR $HOST_S: rank $RANK $what pid file $f is malformed; left in place, nothing signalled"; return 1 ;;
    stale) rm -f "$f"; echo "$HOST_S: rank $RANK $what (pid $PF_PID) had already exited; removed its pid file"; return 0 ;;
  esac
  rc=0; signal_wait "$PF_PID" "$PF_START" "$PF_TAG" TERM "$3" || rc=$?
  if [ "$rc" -eq 1 ]; then
    echo "$HOST_S: rank $RANK $what pid $PF_PID still running ${3}s after SIGTERM; sending SIGKILL"
    rc=0; signal_wait "$PF_PID" "$PF_START" "$PF_TAG" KILL 5 || rc=$?
  fi
  case "$rc" in
    0) rm -f "$f"; echo "$HOST_S: rank $RANK $what pid $PF_PID stopped"; return 0 ;;
    2) echo "ERROR $HOST_S: rank $RANK cannot signal $what pid $PF_PID; pid file $f kept" ;;
    *) echo "ERROR $HOST_S: rank $RANK $what pid $PF_PID did not exit after SIGKILL; pid file $f kept" ;;
  esac
  return 1
}
'

# ---------------------------------------------------------------------------------------------------------
# stop
# ---------------------------------------------------------------------------------------------------------
STOP_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; STOP_TIMEOUT="$3"
'"$PRELUDE"'
run_dir_ok || { echo "$HOST_S: rank $RANK not running (no $RUN_DIR)"; exit 0; }
rc=0
stop_one "$WD_FILE" watchdog "$STOP_TIMEOUT" || rc=1
stop_one "$PID_FILE" kimi-serve "$STOP_TIMEOUT" || rc=1
exit "$rc"
'

stop_rank() { remote "${HOSTS[$1]}" "$STOP_SCRIPT" "$CLUSTER_RUN_DIR" "$1" "$CLUSTER_STOP_TIMEOUT"; }

cmd_stop() {
  local idx rc=0
  if [[ "$DRY_RUN" == 1 ]]; then
    for idx in $RANKS; do
      echo "$(rank_label "$idx"): stop the processes recorded in $CLUSTER_RUN_DIR/rank$idx-watchdog.pid and rank$idx.pid"
    done
    echo "(SIGTERM, SIGKILL after ${CLUSTER_STOP_TIMEOUT} s; only pids whose start time and argv still match)"
    return 0
  fi
  fanout stop_rank
  for idx in $RANKS; do
    sed "s/^/$(rank_label "$idx"): /" "$WORK/stop_rank.$idx"
    if [[ "${FAN_RC[$idx]}" != 0 ]]; then
      [[ "${FAN_RC[$idx]}" == 255 ]] && echo "$(rank_label "$idx"): unreachable (ssh exit 255)" >&2
      echo "$(rank_label "$idx"): stop FAILED" >&2
      rc=1
    fi
  done
  if [[ "$rc" == 0 ]]; then echo "stop: all 6 ranks stopped"; else echo "stop: FAILED on at least one rank; see above" >&2; fi
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------------------
# Exit 0 = kimi-serve running, 3 = not running, 1 = error.
STATUS_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"
'"$PRELUDE"'
s=none; w=none; p=""
if run_dir_ok; then pid_state "$PID_FILE"; s="$PSTATE"; p="$PF_PID"; pid_state "$WD_FILE"; w="$PSTATE"; fi
case "$s" in
  running) a="running pid=$p" ;;
  stale) a="not running (stale pid file, pid $p exited)" ;;
  invalid) a="ERROR malformed pid file $PID_FILE" ;;
  *) a="not running" ;;
esac
echo "$a watchdog=$w MemAvailable=$(avail_mib) MiB"
case "$s" in running) exit 0 ;; invalid) exit 1 ;; *) exit 3 ;; esac
'

HEALTH_SCRIPT='curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://$1:$2/health"; exit 0'

status_rank() { remote "${HOSTS[$1]}" "$STATUS_SCRIPT" "$CLUSTER_RUN_DIR" "$1"; }

cmd_status() {
  local idx rc=0 code
  if [[ "$DRY_RUN" == 1 ]]; then
    echo "status: read the pid files in $CLUSTER_RUN_DIR on all 6 nodes and GET http://$CLUSTER_HTTP_HOST:$CLUSTER_PORT/health on ${HOSTS[0]}"
    return 0
  fi
  fanout status_rank
  for idx in $RANKS; do
    case "${FAN_RC[$idx]}" in
      0) echo "$(rank_label "$idx"): $(tail -n 1 "$WORK/status_rank.$idx")" ;;
      3) echo "$(rank_label "$idx"): $(tail -n 1 "$WORK/status_rank.$idx")"; rc=1 ;;
      *) show_rank_output status_rank "$idx"; echo "$(rank_label "$idx"): status FAILED" >&2; rc=1 ;;
    esac
  done
  code="$(remote "${HOSTS[0]}" "$HEALTH_SCRIPT" "$CLUSTER_HTTP_HOST" "$CLUSTER_PORT" 2>/dev/null)" || code="unreachable"
  echo "rank 0 /health: ${code:-no response}"
  [[ "$code" == 200 ]] || rc=1
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------------------------------------
LOGS_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; LINES="$3"
'"$PRELUDE"'
run_dir_ok && [ -f "$LOG" ] || { echo "$HOST_S: no log at $LOG" >&2; exit 1; }
tail -n "$LINES" "$LOG"
'

cmd_logs() {
  local rank="${1:-all}" lines="${2:-40}" idx rc=0 ranks
  [[ "$lines" =~ ^[1-9][0-9]{0,8}$ ]] || die "logs: line count must be a positive integer"
  if [[ "$rank" == all ]]; then ranks="$RANKS"; else
    [[ "$rank" =~ ^[0-5]$ ]] || die "logs: RANK must be 0..5 or 'all'"
    ranks="$rank"
  fi
  for idx in $ranks; do
    if [[ "$DRY_RUN" == 1 ]]; then echo "$(rank_label "$idx"): tail -n $lines $CLUSTER_RUN_DIR/rank$idx.log"; continue; fi
    [[ "$rank" == all ]] && echo "===== $(rank_label "$idx") ====="
    if ! remote "${HOSTS[$idx]}" "$LOGS_SCRIPT" "$CLUSTER_RUN_DIR" "$idx" "$lines"; then
      echo "$(rank_label "$idx"): logs FAILED (node unreachable or log missing)" >&2
      rc=1
    fi
  done
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------------------------------------
# Pre-flight on one rank. Checks (no weight checksums; see docs/running.md Section 2 for those):
# kimi-serve executable, libkimi_fast.so a regular file, <model>/config.json, <draft>/model.safetensors,
# the pack_v6 shard the engine would load, curl, a private run directory, no live rank process, and
# MemAvailable. Prints "SHA <kimi-serve sha256> <libkimi_fast.so sha256>" and "PACK <path|none>".
PREFLIGHT_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; BIN_IN="$3"; LIB_IN="$4"; MODEL_IN="$5"; DRAFT_IN="$6"; MIN_FREE_GIB="$7"; REQUIRE_PACK="$8"; NENV="$9"; shift 9
'"$PRELUDE"'
BIN="$(expand "$BIN_IN")"; LIB="$(expand "$LIB_IN")"; MODEL="$(expand "$MODEL_IN")"
[ -f "$BIN" ] && [ -x "$BIN" ] || fail "kimi-serve not an executable file at $BIN"
[ -f "$LIB" ] && [ -r "$LIB" ] || fail "libkimi_fast.so not found at $LIB"
[ -f "$MODEL/config.json" ] || fail "model config.json not found in $MODEL"
if [ -n "$DRAFT_IN" ]; then DRAFT="$(expand "$DRAFT_IN")"; [ -f "$DRAFT/model.safetensors" ] || fail "drafter model.safetensors not found in $DRAFT"; fi
command -v curl >/dev/null || fail "curl not installed"
command -v setsid >/dev/null || fail "setsid (util-linux) not installed"
# The shard libkimi_fast.so would load: KIMI_FAST_PACK_DIR (CLUSTER_ENV wins over the login environment),
# else <model>/rank<r>.kimi, else <model>/../kimi-pack-v6/rank<r>.kimi.
PD="${KIMI_FAST_PACK_DIR-}"
i=0; while [ "$i" -lt "$NENV" ]; do case "$1" in KIMI_FAST_PACK_DIR=*) PD="${1#*=}" ;; esac; shift; i=$((i + 1)); done
PACK=""
if [ -n "$PD" ]; then
  case "$PD" in
    off|none|0) ;;
    "~"*) fail "KIMI_FAST_PACK_DIR=$PD: the engine does not expand ~, use an absolute path" ;;
    *) PACK="$PD/rank$RANK.kimi" ;;
  esac
else
  for c in "$MODEL/rank$RANK.kimi" "$MODEL/../kimi-pack-v6/rank$RANK.kimi"; do
    if [ -e "$c" ] || [ -L "$c" ]; then PACK="$c"; break; fi
  done
fi
if [ -n "$PACK" ] && [ -f "$PACK" ] && [ -r "$PACK" ]; then
  PACK="$(cd "$(dirname "$PACK")" && pwd -P)/$(basename "$PACK")"
elif [ -n "$PACK" ] && { [ -e "$PACK" ] || [ -L "$PACK" ]; }; then
  fail "$PACK exists but is not a readable regular file; the engine refuses to boot from it (fix or remove it, or set KIMI_FAST_PACK_DIR=off)"
elif [ "$REQUIRE_PACK" = 1 ]; then
  fail "no pack_v6 shard rank$RANK.kimi (KIMI_FAST_PACK_DIR=${PD:-unset}; looked for ${PACK:-$MODEL/rank$RANK.kimi and $MODEL/../kimi-pack-v6/rank$RANK.kimi}); pack it (docs/running.md Section 2) or set CLUSTER_REQUIRE_PACK=0"
else
  PACK=none
fi
make_run_dir
for f in "$PID_FILE" "$WD_FILE"; do
  pid_state "$f"
  case "$PSTATE" in
    running) fail "rank $RANK already running (pid $PF_PID from $f); run stop first" ;;
    invalid) fail "malformed pid file $f; inspect it, stop the process by hand and remove the file" ;;
  esac
done
A=$(avail_mib)
[ "$A" -ge $((MIN_FREE_GIB * 1024)) ] || fail "MemAvailable ${A} MiB < ${MIN_FREE_GIB} GiB (stop other GPU jobs, downloads, rsync)"
INHERITED="$(env | sed -n "s/^\(KIMI_[A-Za-z0-9_]*\)=.*/\1/p" | tr "\n" " ")"
[ -z "$INHERITED" ] || echo "WARN $HOST_S: the SSH login environment sets ${INHERITED}(kimi-serve inherits them)"
echo "PACK $PACK"
S="$(sha256sum "$BIN" "$LIB")" || fail "sha256sum failed"
echo "SHA $(printf "%s\n" "$S" | sed -n 1p | cut -d" " -f1) $(printf "%s\n" "$S" | sed -n 2p | cut -d" " -f1)"
'

# Watchdog body, run as: setsid bash -c "$WD_BODY" <tag> <pid> <start> <floor MiB> <log>.
WD_BODY='PID="$1"; START="$2"; FLOOR="$3"; LOG="$4"
alive() {
  local s f
  s="$(cat "/proc/$PID/stat" 2>/dev/null)" || return 1
  s="${s##*) }"; read -r -a f <<<"$s"
  [ "${f[0]}" != Z ] && [ "${f[19]:-}" = "$START" ]
}
while alive; do
  A=$(awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo)
  if [ "$A" -lt "$FLOOR" ]; then
    echo "WATCHDOG_KILL $(date -Iseconds) MemAvailable=${A}MiB < ${FLOOR}MiB" >>"$LOG"
    kill -TERM "$PID" 2>/dev/null
    sleep 3
    alive && kill -KILL "$PID" 2>/dev/null
    exit 0
  fi
  sleep 1
done
'

# Launch one rank detached (setsid) with output to its log, verify that the process came up as
# kimi-serve, record it in the pid file, then start and record a MemAvailable watchdog next to it.
LAUNCH_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; BIN_IN="$3"; LIB_IN="$4"; MODEL_IN="$5"; DRAFT_IN="$6"; FLOOR_MIB="$7"; NENV="$8"; shift 8
'"$PRELUDE"'
'"WD_BODY=$(printf '%q' "$WD_BODY")"'
ENV_WORDS=(); i=0; while [ "$i" -lt "$NENV" ]; do ENV_WORDS+=("$1"); shift; i=$((i + 1)); done
BIN="$(expand "$BIN_IN")"; LIB="$(expand "$LIB_IN")"; MODEL="$(expand "$MODEL_IN")"
make_run_dir
for f in "$PID_FILE" "$WD_FILE"; do
  pid_state "$f"
  case "$PSTATE" in running|invalid) fail "rank $RANK: $f exists and is live or malformed; run stop first" ;; esac
done
set -- --model "$MODEL" --lib "$LIB" "$@"
if [ -n "$DRAFT_IN" ]; then set -- --draft "$(expand "$DRAFT_IN")" "$@"; fi
setsid env ${ENV_WORDS[@]+"${ENV_WORDS[@]}"} "$BIN" "$@" >"$LOG" 2>&1 </dev/null &
PID=$!
START="$(proc_start "$PID")" || fail "rank $RANK: kimi-serve exited at once; last log lines: $(tail -n 5 "$LOG" | tr "\n" "|")"
end=$((SECONDS + 10)); ok=0
while [ "$(proc_start "$PID" || true)" = "$START" ]; do
  if [ "$(proc_arg0 "$PID")" = "$BIN" ]; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ]; then
  [ "$(proc_start "$PID" || true)" = "$START" ] && kill -KILL "$PID" 2>/dev/null
  fail "rank $RANK: kimi-serve did not start (pid $PID); last log lines: $(tail -n 5 "$LOG" | tr "\n" "|")"
fi
write_pidfile "$PID_FILE" "$PID" "$START" "$BIN" || { kill -KILL "$PID" 2>/dev/null; fail "rank $RANK: cannot write $PID_FILE"; }
setsid bash -c "$WD_BODY" "$WD_TAG" "$PID" "$START" "$FLOOR_MIB" "$LOG" >/dev/null 2>&1 </dev/null &
WPID=$!
WSTART="$(proc_start "$WPID" || true)"
end=$((SECONDS + 5)); ok=0
while [ -n "$WSTART" ]; do
  if same_proc "$WPID" "$WSTART" "$WD_TAG"; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] && [ "$(proc_start "$WPID" || true)" = "$WSTART" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ] || ! write_pidfile "$WD_FILE" "$WPID" "$WSTART" "$WD_TAG"; then
  [ "$ok" = 1 ] && kill -KILL "$WPID" 2>/dev/null
  stop_one "$PID_FILE" kimi-serve 5 >/dev/null
  fail "rank $RANK: the MemAvailable watchdog did not start; kimi-serve stopped"
fi
same_proc "$PID" "$START" "$BIN" || fail "rank $RANK: kimi-serve (pid $PID) exited during launch; see $LOG"
echo "LAUNCHED rank=$RANK pid=$PID watchdog=$WPID log=$LOG"
'

# One readiness probe: is rank 0 alive, and does /health_generate answer 200 within MAXT seconds?
READY_SCRIPT='RUN_DIR_IN="$1"; RANK=0; HTTP_HOST="$2"; PORT="$3"; MAXT="$4"
'"$PRELUDE"'
run_dir_ok || { echo DEAD; exit 0; }
pid_state "$PID_FILE"; [ "$PSTATE" = running ] || { echo DEAD; exit 0; }
curl -s -o /dev/null -w "%{http_code}\n" --max-time "$MAXT" "http://$HTTP_HOST:$PORT/health_generate?timeout_ms=10000" || echo 000
'

ALIVE_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"
'"$PRELUDE"'
run_dir_ok || { echo "no run directory $RUN_DIR"; exit 1; }
pid_state "$PID_FILE"; [ "$PSTATE" = running ] || { echo "kimi-serve is no longer running; see $LOG"; exit 1; }
'

rank_args() {  # rank_args <rank>: kimi-serve arguments after --draft/--model/--lib, into RANK_ARGS
  RANK_ARGS=(--rank "$1" --peers "$CLUSTER_PEERS" --verbs "$CLUSTER_VERBS"
    --max-model-len "$CLUSTER_MAX_MODEL_LEN" --kv-cache-tokens "$CLUSTER_KV_TOKENS"
    --max-batch-rows "$CLUSTER_MAX_BATCH_ROWS" --spec-len "$CLUSTER_SPEC_LEN")
  if [[ "$CLUSTER_TURBO" == 1 ]]; then RANK_ARGS+=(--turbo); fi
  if [[ "$1" == 0 ]]; then RANK_ARGS+=(--host "$CLUSTER_HTTP_HOST" --port "$CLUSTER_PORT"); fi
  RANK_ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
}

preflight_rank() {
  remote "${HOSTS[$1]}" "$PREFLIGHT_SCRIPT" "$CLUSTER_RUN_DIR" "$1" "$CLUSTER_SERVE_BIN" "$CLUSTER_LIB" \
    "$CLUSTER_MODEL_DIR" "$CLUSTER_DRAFT_DIR" "$CLUSTER_MIN_FREE_GIB" "$CLUSTER_REQUIRE_PACK" \
    "${#ENV_WORDS[@]}" ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}
}

launch_rank() {
  rank_args "$1"
  remote "${HOSTS[$1]}" "$LAUNCH_SCRIPT" "$CLUSTER_RUN_DIR" "$1" "$CLUSTER_SERVE_BIN" "$CLUSTER_LIB" \
    "$CLUSTER_MODEL_DIR" "$CLUSTER_DRAFT_DIR" "$CLUSTER_MEM_FLOOR_MIB" \
    "${#ENV_WORDS[@]}" ${ENV_WORDS[@]+"${ENV_WORDS[@]}"} "${RANK_ARGS[@]}"
}

alive_rank() { remote "${HOSTS[$1]}" "$ALIVE_SCRIPT" "$CLUSTER_RUN_DIR" "$1"; }

# Words printed by --dry-run: bare when they need no quoting, else shell-quoted.
show_words() {
  local w out=""
  for w in "$@"; do
    if [[ "$w" =~ ^[A-Za-z0-9_./:,@%+=~-]+$ ]]; then out+=" $w"; else out+=" $(printf '%q' "$w")"; fi
  done
  printf '%s\n' "${out# }"
}

dry_run_start() {
  local idx cmd
  echo "dry run: nothing is executed. On each node, after pre-flight, start would run (detached, log in"
  echo "$CLUSTER_RUN_DIR/rank<r>.log; ~/ expands to the remote \$HOME):"
  for idx in $RANKS; do
    rank_args "$idx"
    cmd=(setsid env ${ENV_WORDS[@]+"${ENV_WORDS[@]}"} "$CLUSTER_SERVE_BIN")
    if [[ -n "$CLUSTER_DRAFT_DIR" ]]; then cmd+=(--draft "$CLUSTER_DRAFT_DIR"); fi
    cmd+=(--model "$CLUSTER_MODEL_DIR" --lib "$CLUSTER_LIB" "${RANK_ARGS[@]}")
    echo "  $(rank_label "$idx"): $(show_words "${cmd[@]}")"
  done
  echo "pre-flight: kimi-serve and libkimi_fast.so present with identical sha256 on all 6 nodes, model config.json,"
  echo "  drafter model.safetensors, pack_v6 shard $([[ "$CLUSTER_REQUIRE_PACK" == 1 ]] && echo required || echo optional),"
  echo "  no live rank, MemAvailable >= ${CLUSTER_MIN_FREE_GIB} GiB; watchdog floor ${CLUSTER_MEM_FLOOR_MIB} MiB"
  echo "readiness: http://$CLUSTER_HTTP_HOST:$CLUSTER_PORT/health_generate on ${HOSTS[0]}, ${CLUSTER_HEALTH_TIMEOUT} s elapsed-time deadline"
  echo "mode: $([[ "$CLUSTER_TURBO" == 1 ]] && echo '--turbo (lossy)' || echo 'default (lossless)')"
}

# Stop whatever this launch started (only pids recorded in this run's pid files) and exit non-zero.
START_LAUNCHED=0
abort_start() {
  trap - INT TERM
  echo "start: $1" >&2
  if [[ "$START_LAUNCHED" == 1 ]]; then
    wait 2>/dev/null || true   # let in-flight launches record their pid files first
    echo "start: stopping the ranks this launch started ..." >&2
    if cmd_stop >&2; then
      echo "start: cleanup done; logs are kept in $CLUSTER_RUN_DIR on each node" >&2
    else
      echo "start: cleanup FAILED; inspect the nodes and run: $STOP_HINT" >&2
    fi
  fi
  exit 1
}

cmd_start() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --turbo) CLUSTER_TURBO=1; shift ;;
      *) die "start: unknown argument '$1'" ;;
    esac
  done
  if [[ "$DRY_RUN" == 1 ]]; then dry_run_start; return 0; fi

  local idx ref="" sha pack line rc=0 out
  echo "pre-flight on 6 nodes ..."
  fanout preflight_rank
  for idx in $RANKS; do
    out="$WORK/preflight_rank.$idx"
    if [[ "${FAN_RC[$idx]}" != 0 ]]; then show_rank_output preflight_rank "$idx"; rc=1; continue; fi
    grep '^WARN ' "$out" >&2 || true
    sha="$(sed -n 's/^SHA //p' "$out" | tail -n 1)"
    pack="$(sed -n 's/^PACK //p' "$out" | tail -n 1)"
    if [[ ! "$sha" =~ ^[0-9a-f]{64}\ [0-9a-f]{64}$ ]]; then
      echo "$(rank_label "$idx"): pre-flight did not report two SHA-256 digests" >&2; show_rank_output preflight_rank "$idx"; rc=1; continue
    fi
    echo "$(rank_label "$idx"): pack_v6 shard: $pack"
    if [[ -z "$ref" ]]; then ref="$sha"; elif [[ "$sha" != "$ref" ]]; then
      echo "$(rank_label "$idx"): kimi-serve/libkimi_fast.so sha256 differs from rank 0" >&2; rc=1
    fi
  done
  [[ "$rc" == 0 && -n "$ref" ]] || die "pre-flight failed; nothing was started"
  echo "pre-flight OK; identical binaries on all 6 nodes (kimi-serve ${ref%% *}, libkimi_fast.so ${ref##* })"

  trap 'abort_start "interrupted"' INT TERM
  START_LAUNCHED=1
  echo "launching 6 ranks ..."
  fanout launch_rank
  for idx in $RANKS; do
    line="$(grep '^LAUNCHED ' "$WORK/launch_rank.$idx" | tail -n 1 || true)"
    if [[ "${FAN_RC[$idx]}" == 0 && "$line" =~ ^LAUNCHED\ rank=$idx\ pid=[1-9][0-9]*\ watchdog=[1-9][0-9]*\  ]]; then
      echo "$(rank_label "$idx"): ${line#LAUNCHED }"
    else
      show_rank_output launch_rank "$idx"; echo "$(rank_label "$idx"): launch FAILED" >&2; rc=1
    fi
  done
  [[ "$rc" == 0 ]] || abort_start "launch failed"

  echo "waiting up to ${CLUSTER_HEALTH_TIMEOUT} s for rank 0 (${HOSTS[0]}) http://$CLUSTER_HTTP_HOST:$CLUSTER_PORT/health_generate ..."
  local t0=$SECONDS deadline=$((SECONDS + CLUSTER_HEALTH_TIMEOUT)) next_alive=$SECONDS left=0 maxt=0 code=""
  while :; do
    left=$((deadline - SECONDS))
    (( left > 0 )) || break
    if (( SECONDS >= next_alive )); then
      fanout alive_rank
      for idx in $RANKS; do
        case "${FAN_RC[$idx]}" in
          0) ;;
          255) echo "$(rank_label "$idx"): liveness check could not reach the node; retrying" >&2 ;;
          *) show_rank_output alive_rank "$idx"; rc=1 ;;
        esac
      done
      [[ "$rc" == 0 ]] || break
      next_alive=$((SECONDS + 10))
      left=$((deadline - SECONDS)); (( left > 0 )) || break
    fi
    maxt=$(( left < 15 ? left : 15 ))
    code="$(remote "${HOSTS[0]}" "$READY_SCRIPT" "$CLUSTER_RUN_DIR" "$CLUSTER_HTTP_HOST" "$CLUSTER_PORT" "$maxt" 2>/dev/null | tail -n 1)" || code="ssh-failed"
    if [[ "$code" == 200 ]]; then break; fi
    if [[ "$code" == DEAD ]]; then echo "$(rank_label 0): kimi-serve is no longer running" >&2; rc=1; break; fi
    left=$((deadline - SECONDS))
    (( left > 0 )) || break
    sleep $(( left < 2 ? left : 2 ))
  done
  if [[ "$code" != 200 || "$rc" != 0 ]]; then
    echo "cluster did not become healthy (after $((SECONDS - t0)) s); last log lines:" >&2
    cmd_logs all 15 >&2 || true
    abort_start "readiness failed"
  fi
  echo "healthy after $((SECONDS - t0)) s"
  if ! cmd_status; then
    abort_start "post-start status check failed"
  fi
  trap - INT TERM
  echo "mode: $([[ "$CLUSTER_TURBO" == 1 ]] && echo '--turbo (lossy)' || echo 'default (lossless)')"
  return 0
}

# ---------------------------------------------------------------------------------------------------------
case "${1:-help}" in
  start)  shift; validate_config; cmd_start "$@" ;;
  stop)   validate_config; cmd_stop ;;
  status) validate_config; cmd_status ;;
  logs)   shift; validate_config; cmd_logs "$@" ;;
  help)   usage ;;
  *)      usage >&2; die "unknown command '$1'" ;;
esac
