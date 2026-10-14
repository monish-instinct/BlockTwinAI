#!/usr/bin/env bash
# Stop the VeriTwin Besu QBFT network started by start.sh (SIGTERM, then SIGKILL after 30 s).
# --purge also deletes chain data (keeps node keys, genesis and permissions) so the next
# start.sh begins a fresh chain from genesis.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

PURGE=0
if [[ "${1:-}" == "--purge" ]]; then PURGE=1; fi

shopt -s nullglob
pids=()
for pidf in "$VT_BESU_NET"/pids/*.pid; do
  pid="$(cat "$pidf")"
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    pids+=("$pid")
  fi
  rm -f "$pidf"
done

deadline=$(( $(date +%s) + 30 ))
for pid in "${pids[@]+"${pids[@]}"}"; do
  while kill -0 "$pid" 2>/dev/null; do
    if [[ $(date +%s) -ge $deadline ]]; then
      kill -KILL "$pid" 2>/dev/null || true
      break
    fi
    sleep 0.5
  done
done
echo "stopped ${#pids[@]} node(s)"

if [[ "$PURGE" -eq 1 ]]; then
  for d in "$VT_BESU_NET"/node*/data; do
    find "$d" -mindepth 1 -maxdepth 1 ! -name key -exec rm -rf {} +
  done
  echo "chain data purged (keys kept)"
fi
