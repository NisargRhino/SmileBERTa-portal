#!/usr/bin/env bash
# Blocks until something needs a human, then exits. Nothing to poll by hand.
#
# Exits on exactly four conditions, and says which in its last line:
#   DONE    every artefact the plan needs is on disk
#   FAILED  a stage reported failure, or a runner vanished with work left
#   STALLED no log output and no CPU for the stall window
#   DANGER  disk or swap at a level that caused crashes before
#
# The stall test needs both halves. Log silence alone is normal -- a training
# arm prints once per epoch and loading examples prints nothing for minutes. A
# process at 0% CPU alone is normal too, briefly, between stages. Only both
# together, held for the whole window, means wedged.
set -u
cd "$(dirname "$0")/.."
SCRATCH=/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad
RELEASE="${RELEASE:-corpus/v1}"
STALL_MINUTES="${STALL_MINUTES:-18}"
POLL="${POLL:-60}"
LOGS="${LOGS:-$SCRATCH/finish2.log}"

# Byte offset of each log at startup, so only output written from now on is
# examined. Without this the watchdog greps the whole file, matches a failure
# from an earlier attempt that has since been fixed, and exits immediately --
# which it did, reporting a 21:33 failure at 21:35 while the run was healthy.
# A watchdog that re-reports history is worse than none: it trains you to
# ignore it.
# Indexed arrays, not associative: macOS ships bash 3.2, where `declare -A` is
# a runtime error. `bash -n` does not catch it, so the first version of this
# would have died the moment it ran.
LOG_FILES=()
LOG_START=()
for f in $LOGS; do
  LOG_FILES+=("$f")
  if [ -f "$f" ]; then
    LOG_START+=("$(wc -c < "$f" | tr -d ' ')")
  else
    LOG_START+=(0)
  fi
done

new_output() {
  local i=0
  while [ "$i" -lt "${#LOG_FILES[@]}" ]; do
    local f="${LOG_FILES[$i]}"
    [ -f "$f" ] && tail -c "+$(( ${LOG_START[$i]} + 1 ))" "$f" 2>/dev/null
    i=$(( i + 1 ))
  done
}

newest_log_age_minutes() {
  local newest=0 now; now=$(date +%s)
  for f in $LOGS; do
    [ -f "$f" ] || continue
    local m; m=$(stat -f %m "$f")
    [ "$m" -gt "$newest" ] && newest=$m
  done
  [ "$newest" -eq 0 ] && { echo 9999; return; }
  echo $(( (now - newest) / 60 ))
}

busy_cpu() {
  # Any pharmacophore stage using real CPU. Integer compare, so 0% is idle.
  local pids; pids=$(pgrep -f 'pharmacophore\.' || true)
  [ -z "$pids" ] && return 1
  local total; total=$(ps -o pcpu= -p $(echo "$pids" | tr '\n' ',' | sed 's/,$//') 2>/dev/null \
                        | awk '{s+=$1} END {printf "%d", s}')
  [ "${total:-0}" -gt 5 ]
}

runner_alive() { pgrep -f 'priority_run\.sh|follow_on\.sh|finish_run\.sh|finish2\.sh' > /dev/null; }

say() { echo "[$(date '+%H:%M:%S')] $*"; }

stalled_for=0
while :; do
  # ---- a stage said it failed -------------------------------------------------
  if new_output | grep -qE 'FAILED \(exit|STOPPING:' 2>/dev/null; then
    say "FAILED"
    new_output | grep -E 'FAILED \(exit|STOPPING:' | tail -3
    exit 2
  fi

  # ---- everything present ----------------------------------------------------
  # PAPER.md must be NEWER than the results it claims to report. A stale
  # manuscript from the previous run is already sitting on disk, and accepting
  # it as the finished article is exactly the mistake that let a checkpoint
  # ship with invalidated numbers earlier today.
  paper_fresh=0
  if [ -s PAPER.md ] && [ -s "$RELEASE/results/model_geometric.json" ] \
     && [ PAPER.md -nt "$RELEASE/results/model_geometric.json" ]; then
    paper_fresh=1
  fi
  if [ -s "$RELEASE/models/geometric.pt" ] && [ -s "$RELEASE/models/reverse.pt" ] \
     && [ -s "$RELEASE/results/pharmacophore_accuracy.json" ] \
     && [ "$paper_fresh" -eq 1 ] && ! runner_alive; then
    say "DONE"
    exit 0
  fi

  # ---- a runner vanished with work left --------------------------------------
  if ! runner_alive; then
    say "FAILED: no runner process, and the artefacts are not all present"
    for f in models/geometric.pt models/reverse.pt \
             results/pharmacophore_accuracy.json results/model_geometric.json; do
      [ -s "$RELEASE/$f" ] && echo "   have $f" || echo "   MISSING $f"
    done
    exit 3
  fi

  # ---- resources that have bitten before -------------------------------------
  disk_gb=$(df -g / | awk 'NR==2{print $4}')
  swap_free=$(sysctl -n vm.swapusage | sed -n 's/.*free = \([0-9.]*\)M.*/\1/p' | cut -d. -f1)
  if [ "${disk_gb:-99}" -lt 5 ] || [ "${swap_free:-9999}" -lt 150 ]; then
    say "DANGER: disk ${disk_gb}GB free, swap ${swap_free}MB free"
    exit 4
  fi

  # ---- wedged: silent AND idle, for the whole window -------------------------
  age=$(newest_log_age_minutes)
  if [ "$age" -ge "$STALL_MINUTES" ] && ! busy_cpu; then
    stalled_for=$(( stalled_for + POLL ))
    if [ "$stalled_for" -ge $(( STALL_MINUTES * 60 )) ]; then
      say "STALLED: no log output for ${age}m and no CPU in use"
      pgrep -fl 'pharmacophore\.' || echo "   no stage process at all"
      exit 5
    fi
  else
    stalled_for=0
  fi

  sleep "$POLL"
done
