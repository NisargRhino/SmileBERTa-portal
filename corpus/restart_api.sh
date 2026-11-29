#!/usr/bin/env bash
# Restart the local API, killing by PORT rather than by process name.
#
# `pkill -f "python app.py"` silently matches nothing: the interpreter is
# /.../Python.app/Contents/MacOS/Python, capital P, so the old process kept the
# port, the new one failed to bind with "Address already in use", and two
# rounds of testing were done against stale code without noticing. Whoever
# holds the port is the server, whatever it is called.
set -u
cd "$(dirname "$0")/.."
PORT="${PORT:-5001}"
PY="${PY:-/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad/tenv/bin/python}"
LOG="${LOG:-/dev/stdout}"

holder=$(lsof -nP -iTCP:"$PORT" 2>/dev/null | awk '/LISTEN/{print $2}' | head -1)
if [ -n "$holder" ]; then
  echo "killing pid $holder holding port $PORT"
  kill "$holder" 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    lsof -nP -iTCP:"$PORT" 2>/dev/null | grep -q LISTEN || break
    sleep 1
  done
  lsof -nP -iTCP:"$PORT" 2>/dev/null | grep -q LISTEN && { kill -9 "$holder" 2>/dev/null; sleep 2; }
fi
if lsof -nP -iTCP:"$PORT" 2>/dev/null | grep -q LISTEN; then
  echo "port $PORT still held; refusing to start a second copy"
  exit 1
fi

PYTHONPATH=. nohup "$PY" app.py > "$LOG" 2>&1 &
echo "started pid $! on port $PORT"
