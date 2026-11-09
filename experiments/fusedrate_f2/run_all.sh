#!/usr/bin/env bash
# Stage-4 full sweep, SERIAL (one lane = one whole host).
set -uo pipefail
OUT=/scratch/dima/rose-infra/RoSE/experiments/fusedrate_f2
TAGS="${TAGS:-}"
if [ -z "$TAGS" ]; then
  for P in 200 100 50 20; do for A in cwb pinA pinB; do TAGS="$TAGS fusedrate_${P}ms_${A}"; done; done
fi
for tag in $TAGS; do
  grep -q "FQDONE $tag" "$OUT/logs/fq_$tag.log" 2>/dev/null && { echo "$(date -u +%T) SKIP $tag"; continue; }
  [ -s "$OUT/elf/$tag.elf" ] || { echo "$(date -u +%T) SKIP no elf $tag"; continue; }
  echo "$(date -u +%T) submit $tag"
  FQ_TIMEOUT=2400 bash "$OUT/submit_fusedrate.sh" "$tag"
  echo "$(date -u +%T)   $(grep -oE '#### GATES OK.*|#### RESULT NOT USABLE.*|ABORT.*' "$OUT/logs/fq_$tag.log" 2>/dev/null | tail -1)"
done
echo "### FUSEDRATE SWEEP DONE $(date -u +%FT%TZ)"
