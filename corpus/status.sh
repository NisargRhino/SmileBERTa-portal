#!/usr/bin/env bash
# One-call answer to "where is the run". Read-only: starts and kills nothing.
set -u
cd "$(dirname "$0")/.."
SCRATCH=/private/tmp/claude-501/-Users-nisargshah-Documents-cs-SmileBERTa-portal/d5665c0f-0ea0-405a-b676-e25fb81ddc4d/scratchpad
RELEASE="${RELEASE:-corpus/v1}"

echo "## $(date '+%H:%M:%S')"
printf 'forward run   %s\n' "$(pgrep -f final_run.sh  >/dev/null && echo RUNNING || echo stopped)"
printf 'chain waiter  %s\n' "$(pgrep -f chain_rest.sh >/dev/null && echo RUNNING || echo stopped)"
printf 'no-sleep      %s\n' "$(pmset -g assertions 2>/dev/null | grep -q 'PreventUserIdleSystemSleep.*1' && echo held || echo RELEASED)"
printf 'stage procs   %s\n' "$(pgrep -fl 'pharmacophore\.' 2>/dev/null | sed 's/.*pharmacophore\./pharmacophore./' | sort -u | tr '\n' ' ')"

echo
echo "## stages"
grep -hE '^=== \[' "$SCRATCH"/retrain.log "$SCRATCH"/chain.log "$SCRATCH"/chain2.log "$SCRATCH"/chain3.log "$SCRATCH"/priority.log "$SCRATCH"/priority2.log 2>/dev/null | tail -8

echo
echo "## latest numbers"
grep -hE 'macro AUC|^\[unseen|^\[both' "$SCRATCH"/retrain.log 2>/dev/null | tail -6

echo
echo "## artefacts"
for f in results/baselines.json results/model.json results/model_geometric.json \
         results/rule_baseline.json results/reverse.json \
         results/pharmacophore_accuracy.json models/geometric.pt; do
  p="$RELEASE/$f"
  if [ -e "$p" ]; then printf '  %-38s %s\n' "$f" "$(stat -f '%Sm' -t '%d %H:%M' "$p")"
  else printf '  %-38s --\n' "$f"; fi
done

echo
printf 'crashes last 30m  %s\n' "$(find ~/Library/Logs/DiagnosticReports -name 'Python*' -mmin -30 2>/dev/null | wc -l | tr -d ' ')"
printf 'disk free         %s\n' "$(df -h / | awk 'NR==2{print $4}')"
printf 'memory pressure   %s\n' "$(memory_pressure 2>/dev/null | awk -F': ' '/percentage/{print $2}')"
