#!/usr/bin/env bash
# Wait for the new deploy, then exercise the route that took the service down
# and confirm it is still alive afterwards. A 200 is not enough: the previous
# failure killed the process, so health is checked after the heavy request.
set -u
API="${API:-https://smileberta-api.onrender.com}"
DEADLINE=$(( $(date +%s) + ${TIMEOUT:-1500} ))
say() { echo "[$(date '+%H:%M:%S')] $*"; }

# Wait for a restart: uptime drops when the new build takes over.
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  up=$(curl -s -m 60 "$API/health" | sed -n 's/.*"uptime":\([0-9]*\).*/\1/p')
  if [ -n "$up" ] && [ "$up" -lt 180 ]; then
    say "new deploy up (uptime ${up}s)"
    break
  fi
  say "waiting for redeploy (uptime ${up:-?}s)"
  sleep 45
done

code=$(curl -s -m 180 -o /tmp/ph_out.$$ -w '%{http_code}' -X POST "$API/pharmacophore" \
  -H 'Content-Type: application/json' \
  -d '{"smiles":"NC(=N)c1ccccc1","pdb_id":"3PTB"}')
say "POST /pharmacophore -> HTTP $code"
head -c 300 /tmp/ph_out.$$; echo; rm -f /tmp/ph_out.$$

sleep 5
say "health AFTER the heavy request:"
curl -s -m 90 "$API/health" | head -c 300
echo
[ "$code" = "200" ] || exit 1
