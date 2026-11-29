#!/usr/bin/env bash
# Keep the corpus materialised for as long as a stage is reading it.
#
# Pinning once at the start was not enough: iCloud evicted a record shard 76
# minutes into a 111-minute stage and the read raised TimeoutError. This
# touches every shard every few minutes, which resets the eviction clock, and
# exits on its own when no stage is left running so it cannot linger.
set -u
cd "$(dirname "$0")/.."
RELEASE="${RELEASE:-corpus/v1}"
INTERVAL="${INTERVAL:-240}"
LOG="${LOG:-/dev/stdout}"

while pgrep -f 'chain_rest\.sh|final_run\.sh' > /dev/null; do
  start=$(date +%s)
  # head -c1 forces materialisation of a dataless file; failures are ignored
  # because a shard being written to right now is not a problem to solve here.
  touched=$(find "$RELEASE/records" "$RELEASE/atom_order" -name '*.jsonl' \
              -exec head -c1 {} \; 2>/dev/null | wc -c | tr -d ' ')
  echo "[$(date '+%H:%M:%S')] warmed $touched shards in $(( $(date +%s) - start ))s" >> "$LOG"
  sleep "$INTERVAL"
done
echo "[$(date '+%H:%M:%S')] no stage running, keep-warm exiting" >> "$LOG"
