#!/usr/bin/env bash
# Ordered by what the answer is needed for, not by what the paper lists first.
#
# What matters: (1) is the per-atom prediction accurate for a drug you type in,
# (2) can it rank fragments from a pocket. (2) is already measured and sitting
# in results/reverse.json. (1) needs the unseen_protein regime, the production
# checkpoint, and the per-molecule accuracy -- in that order and nothing else.
# So unseen_protein runs alone and first, the checkpoint follows it immediately,
# and the two regimes that exist only for the paper's table run afterwards.
#
# Not parallelised across regimes on purpose. There are 11 cores but swap is
# down to ~640 MB of 13 GB, and three training processes at ~1.9 GB resident is
# how the SIGBUS crashes started. Threads inside one process are free; a second
# process is not. Each stage gets the cores instead.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
EPOCHS="${EPOCHS:-30}"
# Thread count deliberately left at torch's default. Forcing
# OMP_NUM_THREADS=10 doubled the epoch time -- 74s to 172s -- because the model
# trains on MPS and the GPU path does not want ten CPU threads competing for
# eleven cores. Measured, not assumed; the "speedup" was a slowdown.
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }

run() {
  local label="$1"; shift
  say "$label"
  if "$@"; then say "$label OK"; else
    local s=$?; say "$label FAILED (exit $s) -- stopping"; exit "$s"; fi
}
need() { [ -s "$1" ] || { say "STOPPING: missing $1 ($2)"; exit 1; }; }

need "$RELEASE/splits/unseen_protein.csv" "everything"

# ── What the question actually needs ──────────────────────────────────────────
run "geometric: unseen_protein" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.train_geometric --release "$RELEASE" \
    --regimes unseen_protein --epochs "$EPOCHS"
need "$RELEASE/results/model_geometric.json" "the checkpoint gate"

run "production checkpoint" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.train_production --release "$RELEASE"
need "$RELEASE/models/geometric.pt" "the accuracy measurement"

run "per-molecule accuracy" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.pharmacophore_accuracy --release "$RELEASE" \
    --regime unseen_protein
say "### THE ANSWER IS IN $RELEASE/results/pharmacophore_accuracy.json"

# ── Everything the paper additionally needs ───────────────────────────────────
run "rule baseline" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.rule_baseline --release "$RELEASE"
run "geometric: remaining regimes" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.train_geometric --release "$RELEASE" \
    --regimes unseen_ligand both_unseen --epochs "$EPOCHS" \
    --out "$RELEASE/results/model_geometric_rest.json"
run "merge regimes" env PYTHONPATH=. "$PY" -u -m pharmacophore.merge_regimes \
    --release "$RELEASE"
run "paper figures" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.figures --release "$RELEASE" --paper
run "manuscript"    env PYTHONPATH=. "$PY" -u -m pharmacophore.paper --release "$RELEASE"
run "latex package" env PYTHONPATH=. "$PY" -u -m pharmacophore.latex --release "$RELEASE"
say "ALL DONE"
