#!/usr/bin/env bash
# Stage-5 REAL micro-ROS arms, SERIAL (one lane = one whole host).
#
# FQ_TIMEOUT is per-placement, not a global constant. Placement A puts fused on
# the gemmini hart where one inference costs ~291 ms, and rclc does not queue a
# backlog for a late timer -- it fires once when the executor next spins -- so
# fused simply runs back-to-back and needs ~20 * 0.3 = 6 s of GUEST time to
# deliver the 20 instances XPU-RT delivers inside the 400 ms horizon. At the
# ~190x FireSim slowdown the 20 ms A cell is a ~20 min run, where every B cell
# and every stage-4 cell is ~400 ms of guest time and fits in 2400 s easily.
# Sizing them all at 2400 s would silently truncate the A cells; sizing them all
# at 7200 s would let a genuinely hung cell burn 2 h of lane time.
set -uo pipefail
OUT=/scratch/dima/rose-infra/RoSE/experiments/fusedrate_f2
TAGS="${TAGS:-}"
if [ -z "$TAGS" ]; then
  # B first: they are the cheap cells, and a B pass proves the ELF/harness path
  # before the expensive A cells commit ~20 min of lane each.
  for A in urosB urosA; do for P in 200 100 50 20; do TAGS="$TAGS fusedrate_${P}ms_${A}"; done; done
fi
for tag in $TAGS; do
  grep -q "FQDONE $tag" "$OUT/logs/fq_$tag.log" 2>/dev/null && { echo "$(date -u +%T) SKIP $tag"; continue; }
  [ -s "$OUT/elf/$tag.elf" ] || { echo "$(date -u +%T) SKIP no elf $tag"; continue; }
  case "$tag" in *_urosA) T=7200; FH=0 ;; *) T=2400; FH=2 ;; esac
  # The declared fused instance target for this period (the schedules' own:
  # 400 ms horizon / P). Passed to the submit gate as a per-cell identity
  # discriminator -- the rclc harness prints no tag, so without this a cell
  # could silently adopt another cell's uartlog.
  P=$(sed -E 's/^fusedrate_([0-9]+)ms_.*/\1/' <<<"$tag")
  case "$P" in 200) FI=2 ;; 100) FI=4 ;; 50) FI=8 ;; 20) FI=20 ;; *) FI="" ;; esac
  echo "$(date -u +%T) submit $tag (fq timeout ${T}s, expect fused hart=$FH inst=$FI)"
  FQ_TIMEOUT=$T EXP_FUSED_HART=$FH EXP_FUSED_INST=$FI \
    bash "$OUT/submit_fusedrate.sh" "$tag"
  echo "$(date -u +%T)   $(grep -oE '#### GATES OK.*|#### INVALID.*|#### IDENTITY.*|#### RESULT NOT USABLE.*|ABORT.*' "$OUT/logs/fq_$tag.log" 2>/dev/null | tail -1)"
  grep -oE '#### (placement|fused instances) OK.*' "$OUT/logs/fq_$tag.log" 2>/dev/null | sed 's/^/           /'
done
echo "### FUSEDRATE UROS SWEEP DONE $(date -u +%FT%TZ)"
