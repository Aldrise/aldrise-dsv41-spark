#!/usr/bin/env bash
# ALDRISE Engine DSV41 — Multi-Spark Cluster Manager (TP=3 or TP=4)
# Supports any 3-Spark topology (3-ring, switched, or arbitrary-hub chain)
# and any 4-Spark topology (4-Spark Dual-Rail 200G square ring or switched).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-help}"
shift || true

NODES_CSV="${ALDRISE_NODES:-}"
HEAD_IP="${ALDRISE_HEAD_IP:-}"
MODEL_DIR="${ALDRISE_MODEL_DIR:-}"
ENGRAM_DIR="${ALDRISE_ENGRAM_DIR:-}"
PORT="${ALDRISE_PORT:-21888}"
RDMA_PORT="${ALDRISE_RDMA_PORT:-29540}"
REMOTE_DIR="${ALDRISE_REMOTE_DIR:-$REPO_DIR}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes)      NODES_CSV="$2"; shift 2 ;;
    --head-ip)    HEAD_IP="$2"; shift 2 ;;
    --model-dir)  MODEL_DIR="$2"; shift 2 ;;
    --engram-dir) ENGRAM_DIR="$2"; shift 2 ;;
    --port)       PORT="$2"; shift 2 ;;
    --rdma-port)  RDMA_PORT="$2"; shift 2 ;;
    --workdir)    REMOTE_DIR="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

usage() {
  cat >&2 <<EOF
Usage:
  $0 start  --nodes host0,host1,host2[,host3] --head-ip RANK0_IP --model-dir DIR --engram-dir DIR [--port 21888] [--workdir DIR]
  $0 stop   --nodes host0,host1,host2[,host3]
  $0 status --nodes host0,host1,host2[,host3]
  $0 health --head-ip RANK0_IP [--port 21888]

Notes:
  - Pass 3 hosts in --nodes for TP=3, or 4 hosts in --nodes for TP=4.
  - RoCE v2 NICs, GID indices, subnets, and collective topology (TOPO_MESH_3,
    TOPO_HUB_3, TOPO_RING_4, TOPO_MESH_4) are auto-discovered at startup.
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

case "$ACTION" in
  stop)
    [[ -n "$NODES_CSV" ]] || { usage; exit 2; }
    IFS=',' read -r -a NODES <<< "$NODES_CSV"
    for h in "${NODES[@]}"; do
      echo "[stop] $h"
      run_on_host "$h" "pkill -x aldrise_dsv41 || true; sleep 0.5; pkill -9 -x aldrise_dsv41 || true"
    done
    ;;

  status)
    [[ -n "$NODES_CSV" ]] || { usage; exit 2; }
    IFS=',' read -r -a NODES <<< "$NODES_CSV"
    for idx in "${!NODES[@]}"; do
      h="${NODES[$idx]}"
      echo "=== Rank $idx ($h) ==="
      run_on_host "$h" "pgrep -a -x aldrise_dsv41 || echo '  (stopped)'; free -h | awk 'NR==2{print \"  UMA: used=\"\$3\" avail=\"\$7}'; grep DSV41_RDMA /tmp/aldrise_dsv41_r${idx}.log 2>/dev/null || true"
    done
    ;;

  health)
    [[ -n "$HEAD_IP" ]] || HEAD_IP="127.0.0.1"
    curl -sf "http://${HEAD_IP}:${PORT}/health" && echo
    ;;

  start)
    [[ -n "$NODES_CSV" && -n "$HEAD_IP" && -n "$MODEL_DIR" && -n "$ENGRAM_DIR" ]] || { usage; exit 2; }
    IFS=',' read -r -a NODES <<< "$NODES_CSV"
    TP_SIZE="${#NODES[@]}"
    if [[ "$TP_SIZE" -ne 3 && "$TP_SIZE" -ne 4 ]]; then
      echo "Error: --nodes must list 3 hosts (TP=3) or 4 hosts (TP=4), got $TP_SIZE" >&2
      exit 2
    fi

    for h in "${NODES[@]}"; do
      run_on_host "$h" "pkill -x aldrise_dsv41 || true; sleep 0.5; pkill -9 -x aldrise_dsv41 || true"
    done

    for rank in "${!NODES[@]}"; do
      h="${NODES[$rank]}"
      EXTRA=""
      if [[ "$rank" -eq 0 ]]; then
        EXTRA="--host 0.0.0.0 --port ${PORT}"
      fi
      LOG="/tmp/aldrise_dsv41_r${rank}.log"
      echo "[start] Launching rank ${rank}/${TP_SIZE} on ${h} (log: ${LOG})"
      run_on_host "$h" "python3 -c 'import subprocess, os; os.chdir(\"${REMOTE_DIR}\"); f=open(\"${LOG}\",\"wb\"); subprocess.Popen([\"./bin/aldrise_dsv41\",\"--tp-size\",\"${TP_SIZE}\",\"--rank\",\"${rank}\",\"--head-ip\",\"${HEAD_IP}\",\"--rdma-port\",\"${RDMA_PORT}\",\"--model-dir\",\"${MODEL_DIR}\",\"--engram-dir\",\"${ENGRAM_DIR}\",\"--tokmap\",\"assets/engram_tokmap.bin\"] + \"${EXTRA}\".split(), stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)'"
      [[ "$rank" -eq 0 ]] && sleep 0.5
    done

    echo "[wait] Waiting up to 360s for http://${HEAD_IP}:${PORT}/health ..."
    for i in $(seq 1 360); do
      if curl -sf "http://${HEAD_IP}:${PORT}/health" >/dev/null 2>&1; then
        echo "[ready] Cluster healthy after ${i}s: http://${HEAD_IP}:${PORT}/v1/chat/completions"
        "$0" status --nodes "$NODES_CSV"
        exit 0
      fi
      sleep 1
    done
    echo "[error] Timed out waiting for /health. Check /tmp/aldrise_dsv41_r*.log on each node." >&2
    exit 1
    ;;

  *)
    usage
    exit 2
    ;;
esac
