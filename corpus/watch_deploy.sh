#!/usr/bin/env bash
# Block until the deployed API serves the pharmacophore routes, then exit.
#
# Free-tier services sleep, so the first request can take ~60s to wake one.
# A slow first response is not a failure and must not be reported as one.
set -u
API="${API:-https://smileberta-api.onrender.com}"
DEADLINE=$(( $(date +%s) + ${TIMEOUT:-1500} ))
say() { echo "[$(date '+%H:%M:%S')] $*"; }

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  body=$(curl -s -m 60 "$API/pharmacophore/status" 2>/dev/null)
  code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' "$API/pharmacophore/status" 2>/dev/null)
  if [ "$code" = "200" ]; then
    if printf '%s' "$body" | grep -q '"available": *true'; then
      say "LIVE: pharmacophore model available"
      printf '%s\n' "$body" | head -c 600
      exit 0
    fi
    say "route up but model not available yet: $(printf '%s' "$body" | head -c 200)"
  else
    say "HTTP $code (waking or still building)"
  fi
  sleep 45
done
say "TIMED OUT waiting for the deploy"
curl -s -m 60 "$API/health" | head -c 400
exit 1
