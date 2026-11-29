#!/usr/bin/env bash
# Resumes at the two stages that failed on argument and unpacking errors.
#
# The template path is not hardcoded to a scratchpad directory: that is wiped
# on cleanup, which is why the latex stage had nothing to point at. It is
# re-extracted from the zip in the repo each time, into its own empty dir.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
RELEASE="${RELEASE:-corpus/v1}"
TEMPLATE="${TEMPLATE:?pass TEMPLATE=/path/to/sn-article-template}"
say() { echo "=== [$(date '+%H:%M:%S')] $*"; }
run() { local l="$1"; shift; say "$l"; if "$@"; then say "$l OK"; else
  local s=$?; say "$l FAILED (exit $s) -- stopping"; exit "$s"; fi; }

run "latex package" env PYTHONPATH=. "$PY" -u -m pharmacophore.latex \
    --release "$RELEASE" --template "$TEMPLATE"
run "reverse model" env PYTHONPATH=. "$PY" -u -m pharmacophore.reverse_serve \
    --release "$RELEASE" --regime unseen_protein
say "ALL DONE"
ls -la "$RELEASE/models/"
