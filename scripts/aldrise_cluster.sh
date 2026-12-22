#!/usr/bin/env bash
# ALDRISE Engine DSV41 V2 — Multi-Spark Cluster Manager (TP=3 or TP=4)
# Supports 3-Spark and 4-Spark switchless Dual-Rail 200G ConnectX-7 RoCE v2 clusters.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-help}"
shift || true

NODES_CSV="${ALDRISE_NODES:-}"
HEAD_IP="${ALDRISE_HEAD_IP:-}"
MODEL_DIR="${ALDRISE_MODEL_DIR:-}"
ENGRAM_DIR="${ALDRISE_ENGRAM_DIR:-}"
PRESET_JSON="${ALDRISE_PRESET_JSON:-configs/golden_w70_flags.json}"
PORT="${ALDRISE_PORT:-21888}"
RDMA_PORT="${ALDRISE_RDMA_PORT:-29540}"
REMOTE_DIR="${ALDRISE_REMOTE_DIR:-$REPO_DIR}"
STARTUP_TIMEOUT="${ALDRISE_STARTUP_TIMEOUT:-360}"
BIN_NAME="aldrise_dsv41_v2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes|--head-ip|--model-dir|--engram-dir|--preset-json|--port|--rdma-port|--workdir)
      [[ $# -ge 2 ]] || { echo "Error: $1 requires a value" >&2; exit 2; }
      ;;
  esac
  case "$1" in
    --help|-h)     ACTION=help; break ;;
    --nodes)       NODES_CSV="$2"; shift 2 ;;
    --head-ip)     HEAD_IP="$2"; shift 2 ;;
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --engram-dir)  ENGRAM_DIR="$2"; shift 2 ;;
    --preset-json) PRESET_JSON="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --rdma-port)   RDMA_PORT="$2"; shift 2 ;;
    --workdir)     REMOTE_DIR="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

usage() {
  cat >&2 <<EOF
Usage:
  $0 start  --nodes host0,host1,host2,host3 --head-ip RANK0_IP --model-dir DIRS --engram-dir DIRS [--preset-json configs/golden_w70_flags.json] [--port 21888] [--rdma-port 29540] [--workdir DIR]
  $0 stop   --nodes host0,host1,host2[,host3]
  $0 status --nodes host0,host1,host2[,host3]
  $0 health --head-ip RANK0_IP [--port 21888]

Notes:
  - Pass 4 hosts in --nodes for TP=4 (recommended) or 3 hosts for TP=3.
  - --model-dir and --engram-dir accept either one shared path or one comma-separated path per host.
  - --preset-json defaults to configs/golden_w70_flags.json (pass "" to disable).
  - Any DSV41_* variables already set in the caller environment override the preset JSON.
EOF
}

run_on_host() {
  local host="$1"
  local cmd="$2"
  if [[ "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
    bash -c "$cmd"
  else
    ssh -n "$host" "$cmd"
  fi
}

parse_list() {
  local option="$1" value="$2" count="${4:-0}" item
  local -n entries="$3"
  if [[ -z "$value" || "$value" == *, || "$value" == *$'\n'* || "$value" == *$'\r'* ]]; then
    echo "Error: $option requires nonempty, single-line entries" >&2
    return 2
  fi
  IFS=',' read -r -a entries <<< "$value"
  for item in "${entries[@]}"; do
    if [[ "$item" != *[![:space:]]* ]]; then
      echo "Error: $option contains an empty entry" >&2
      return 2
    fi
  done
  if (( count )); then
    if (( ${#entries[@]} == 1 )); then
      while (( ${#entries[@]} < count )); do entries+=("${entries[0]}"); done
    elif (( ${#entries[@]} != count )); then
      echo "Error: $option expects 1 or $count paths in --nodes order, got ${#entries[@]}" >&2
      return 2
    fi
  fi
}

run_argv_on_host() {
  local host="$1" cmd
  shift
  printf -v cmd "'%s' " "${@//\'/\'\\\'\'}"
  run_on_host "$host" "$cmd"
}

case "$ACTION" in
  help|--help|-h) usage ;;

  stop)
    [[ -n "$NODES_CSV" ]] || { usage; exit 2; }
    IFS=',' read -r -a NODES <<< "$NODES_CSV"
    for h in "${NODES[@]}"; do
      echo "[stop] $h"
      run_on_host "$h" "pkill -x ${BIN_NAME} || true; sleep 0.5; pkill -9 -x ${BIN_NAME} || true"
    done
    ;;

  status)
    [[ -n "$NODES_CSV" ]] || { usage; exit 2; }
    IFS=',' read -r -a NODES <<< "$NODES_CSV"
    for idx in "${!NODES[@]}"; do
      h="${NODES[$idx]}"
      echo "=== Rank $idx ($h) ==="
      run_on_host "$h" "pgrep -a -x ${BIN_NAME} || echo '  (stopped)'; free -h | awk 'NR==2{print \"  UMA: used=\"\$3\" avail=\"\$7}'"
    done
    ;;

  health)
    [[ -n "$HEAD_IP" ]] || HEAD_IP="127.0.0.1"
    curl -sf "http://${HEAD_IP}:${PORT}/health" && echo
    ;;

  start)
    [[ -n "$NODES_CSV" && -n "$HEAD_IP" && -n "$MODEL_DIR" && -n "$ENGRAM_DIR" ]] || { usage; exit 2; }
    parse_list --nodes "$NODES_CSV" NODES
    TP_SIZE="${#NODES[@]}"
    if [[ "$TP_SIZE" -ne 3 && "$TP_SIZE" -ne 4 ]]; then
      echo "Error: --nodes must list 3 hosts (TP=3) or 4 hosts (TP=4), got $TP_SIZE" >&2
      exit 2
    fi
    parse_list --model-dir "$MODEL_DIR" MODEL_DIRS "$TP_SIZE"
    parse_list --engram-dir "$ENGRAM_DIR" ENGRAM_DIRS "$TP_SIZE"

    for h in "${NODES[@]}"; do
      run_on_host "$h" "pkill -x ${BIN_NAME} || true; sleep 0.5; pkill -9 -x ${BIN_NAME} || true"
    done

    for rank in "${!NODES[@]}"; do
      h="${NODES[$rank]}"
      EXTRA=()
      if [[ "$rank" -eq 0 ]]; then
        EXTRA+=(--host 0.0.0.0 --port "$PORT")
      fi
      LOG="/tmp/${BIN_NAME}_r${rank}.log"
      echo "[start] Launching rank ${rank}/${TP_SIZE} on ${h} (log: ${LOG})"
      run_argv_on_host "$h" python3 -c '
import json, os, subprocess, sys

def host_path(path):
    for prefix in ("~", "$HOME", "${HOME}"):
        if path == prefix or path.startswith(prefix + "/"):
            return os.path.expanduser("~") + path[len(prefix):]
    return path

workdir, bin_name, log, tp, rank, head, rdma, model, engram, preset, *extra = sys.argv[1:]
os.chdir(host_path(workdir))
env = os.environ.copy()
if preset and os.path.isfile(preset):
    for k, v in json.loads(open(preset).read()).items():
        env.setdefault(str(k), str(v))
cmd = [f"./bin/{bin_name}", "--tp-size", tp, "--rank", rank,
       "--head-ip", head, "--rdma-port", rdma,
       "--model-dir", host_path(model), "--engram-dir", host_path(engram),
       "--tokmap", "assets/engram_tokmap.bin", *extra]
with open(log, "wb") as f:
    subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
' "$REMOTE_DIR" "$BIN_NAME" "$LOG" "$TP_SIZE" "$rank" "$HEAD_IP" "$RDMA_PORT" \
        "${MODEL_DIRS[$rank]}" "${ENGRAM_DIRS[$rank]}" "$PRESET_JSON" "${EXTRA[@]}"
      [[ "$rank" -eq 0 ]] && sleep 0.5
    done

    echo "[wait] Waiting up to ${STARTUP_TIMEOUT}s for http://${HEAD_IP}:${PORT}/health ..."
    for ((i = 1; i <= STARTUP_TIMEOUT; ++i)); do
      if curl -sf "http://${HEAD_IP}:${PORT}/health" >/dev/null 2>&1; then
        echo "[ready] Cluster healthy after ${i}s: http://${HEAD_IP}:${PORT}/v1/chat/completions"
        "$0" status --nodes "$NODES_CSV"
        exit 0
      fi
      sleep 1
    done
    echo "[error] Timed out waiting for /health. Check /tmp/${BIN_NAME}_r*.log on each node." >&2
    exit 1
    ;;

  *)
    usage
    exit 2
    ;;
esac
