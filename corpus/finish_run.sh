#!/usr/bin/env bash
# Resumes after the figures crash: everything before it is already on disk.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }
run() { local l="$1"; shift; say "$l"; if "$@"; then say "$l OK"; else
  local s=$?; say "$l FAILED (exit $s) -- stopping"; exit "$s"; fi; }

run "paper figures" env PYTHONPATH=. "$PY" -u -m pharmacophore.figures --release "$RELEASE" --paper
run "manuscript"    env PYTHONPATH=. "$PY" -u -m pharmacophore.paper   --release "$RELEASE"
run "latex package" env PYTHONPATH=. "$PY" -u -m pharmacophore.latex   --release "$RELEASE"
run "reverse model" env PYTHONPATH=. "$PY" -u -m pharmacophore.reverse_serve \
    --release "$RELEASE" --regime unseen_protein
say "ALL DONE"
ls -la "$RELEASE/models/"
