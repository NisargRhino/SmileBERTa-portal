#!/usr/bin/env bash
# Runs after priority_run.sh: the pieces the website needs that the paper does
# not. Kept separate so a failure here cannot touch the manuscript, and so the
# reverse model does not compete for memory with the geometric training.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }
run() {
  local label="$1"; shift
  say "$label"
  if "$@"; then say "$label OK"; else
    local s=$?; say "$label FAILED (exit $s)"; exit "$s"; fi
}

while pgrep -f 'priority_run\.sh' > /dev/null; do sleep 30; done
say "priority run finished"

# The forward checkpoint must exist, or there is no demo to serve either half of.
[ -s "$RELEASE/models/geometric.pt" ] || { say "STOPPING: no forward checkpoint"; exit 1; }

run "reverse model (pocket -> fragments)" env PYTHONPATH=. "$PY" -u \
    -m pharmacophore.reverse_serve --release "$RELEASE" --regime unseen_protein

[ -s "$RELEASE/models/reverse.pt" ] || { say "STOPPING: reverse model not written"; exit 1; }
say "ALL MODELS READY -- forward + reverse, both from aligned features"
ls -la "$RELEASE/models/"
