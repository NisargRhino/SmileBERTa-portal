#!/usr/bin/env bash
# Chains everything that follows the forward run, so no stage waits on a human.
#
# Written after two hours were lost to exactly that: the atom-order shards
# finished and nothing was watching for them to exit, so the box idled until
# someone asked. Each stage here starts the moment the one before it exits.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }

while pgrep -f 'final_run\.sh' > /dev/null; do sleep 30; done
say "forward run finished"

say "rule baseline"
PYTHONPATH=. "$PY" -u -m pharmacophore.rule_baseline --release "$RELEASE"

say "reverse direction"
PYTHONPATH=. "$PY" -u -m pharmacophore.reverse --release "$RELEASE"

say "paper figures"
PYTHONPATH=. "$PY" -u -m pharmacophore.figures --release "$RELEASE" --paper

# Gated: train_production refuses to write a checkpoint unless the ablation
# verdict computed from THIS run says the pocket is used. That gate is the
# point -- the previous checkpoint passed it on scrambled features.
say "production checkpoint"
PYTHONPATH=. "$PY" -u -m pharmacophore.train_production --release "$RELEASE"

say "per-molecule pharmacophore accuracy"
PYTHONPATH=. "$PY" -u -m pharmacophore.pharmacophore_accuracy --release "$RELEASE"

say "manuscript"
PYTHONPATH=. "$PY" -u -m pharmacophore.paper --release "$RELEASE"
PYTHONPATH=. "$PY" -u -m pharmacophore.latex --release "$RELEASE"

say "ALL DONE -- numbers, figures, checkpoint and manuscript all from aligned features"
