#!/usr/bin/env bash
# Chains everything that follows the forward run, so no stage waits on a human.
#
# Two lessons are built in, both learned the hard way on 28 Nov.
#
# 1. A stage that fails must stop the stages that depend on it. The first
#    version of this script ran straight through a failed geometric stage,
#    so train_production read the PREVIOUS run's results, passed its ablation
#    gate on numbers a bug had already invalidated, and wrote a checkpoint
#    advertising a pocket gain nothing had measured. "ALL DONE" was printed.
#    Every stage below now states the file it needs and refuses without it.
#
# 2. This repo lives in an iCloud-synced Documents folder, and iCloud evicted a
#    record shard mid-run -- reading it raised TimeoutError: Operation timed
#    out, 76 minutes into a 111-minute stage. The corpus is pinned local before
#    anything reads it.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }

# Refuse to start a stage whose input is missing: better a clear stop than a
# confident number computed from whatever was lying around.
need() {
  if [ ! -s "$1" ]; then
    say "STOPPING: $2 needs $1, which is missing or empty"
    exit 1
  fi
}

run() {
  local label="$1"; shift
  say "$label"
  if "$@"; then
    say "$label OK"
  else
    local status=$?
    say "$label FAILED (exit $status) -- stopping, later stages would read stale files"
    exit "$status"
  fi
}

pin_corpus() {
  # Materialise every evicted file so a long read cannot time out halfway.
  command -v brctl >/dev/null 2>&1 || return 0
  say "pinning corpus local (iCloud eviction guard)"
  brctl download "$RELEASE" >/dev/null 2>&1 || true
  # Touching every shard forces materialisation for anything brctl missed.
  find "$RELEASE/records" "$RELEASE/atom_order" -name '*.jsonl' -exec head -c1 {} \; \
    > /dev/null 2>&1 || true
}

while pgrep -f 'final_run\.sh' > /dev/null; do sleep 30; done
say "forward run finished"
pin_corpus

need "$RELEASE/splits/unseen_protein.csv" "everything"

run "rule baseline"  env PYTHONPATH=. "$PY" -u -m pharmacophore.rule_baseline --release "$RELEASE"
run "geometric model" env PYTHONPATH=. "$PY" -u -m pharmacophore.train_geometric --release "$RELEASE" --epochs "${EPOCHS:-30}"

need "$RELEASE/results/model_geometric.json" "the checkpoint gate"

run "reverse direction" env PYTHONPATH=. "$PY" -u -m pharmacophore.reverse --release "$RELEASE"
run "paper figures"     env PYTHONPATH=. "$PY" -u -m pharmacophore.figures --release "$RELEASE" --paper

# Gated: train_production refuses to write a checkpoint unless the ablation
# verdict computed from THIS run says the pocket is used, and now also refuses
# results older than the splits they claim to describe.
run "production checkpoint" env PYTHONPATH=. "$PY" -u -m pharmacophore.train_production --release "$RELEASE"

need "$RELEASE/models/geometric.pt" "the per-molecule accuracy and the paper"

run "per-molecule accuracy" env PYTHONPATH=. "$PY" -u -m pharmacophore.pharmacophore_accuracy --release "$RELEASE"
run "manuscript"            env PYTHONPATH=. "$PY" -u -m pharmacophore.paper --release "$RELEASE"
run "latex package"         env PYTHONPATH=. "$PY" -u -m pharmacophore.latex --release "$RELEASE"

say "ALL DONE -- every number, the checkpoint and the manuscript from aligned features"
