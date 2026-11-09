#!/usr/bin/env bash
# Dispatch ONE fused_full (FusedSensorNet) ELF to the fq pool.
#   submit_fused.sh <tag>      e.g. fused_val_gem, fused_val_rvv
#
# Same gates as submit_k1rate.sh, verbatim -- identity, entries-vs-schedule,
# fault signatures, non-zero trace rows -- because `*** PASSED ***` is FireSim's
# exit status, not a verification.
#
# Modelled on experiments/sched_algo_sweep10/fpga/submit_cell.sh, keeping ALL
# of its silent-failure gates, because `*** PASSED ***` is FireSim's exit
# status, not a verification: a run can report PASSED + rc=0 having executed
# ZERO dispatches. The gates differ per arm only in the identity check, since
# the uROS harness emits its own ros_trace rather than `xpurt-runner:
# schedule=<tag>`.
set -uo pipefail
TAG=$1
R=/scratch/dima/rose-infra/RoSE; OUT=$R/experiments/fusedrate_f2
mkdir -p $OUT/logs $OUT/res
exec > $OUT/logs/fq_$TAG.log 2>&1
MGR=${FQ_MGR:-ubuntu@3.88.218.39}; KEY=${FQ_KEY:-~/.ssh/firesim.pem}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15 -i $KEY)
HW=${FQ_HW:-f2_quad_hetero_norose_tacit_q31_60mhz}
case "$TAG" in
  fusedrate_*_cwb|fusedrate_*_pin*) ARM=xpurt ;;
  fusedrate_*_urosA|fusedrate_*_urosB) ARM=uros ;;
  *) echo "ABORT cannot infer arm from tag $TAG"; exit 1 ;;
esac
echo "### submit $TAG arm=$ARM hw=$HW $(date -u +%FT%TZ)"
[ -s "$OUT/elf/$TAG.elf" ] || { echo "ABORT no elf $OUT/elf/$TAG.elf"; exit 1; }

# Expected dispatch count: for XPU-RT it is the schedule's own; uROS iteration
# counts are EMERGENT (the harness runs periodics until the one-shot finishes),
# so there is no count to assert -- which is why metric A anchors on the
# aperiodic network and not on periodic instance counts.
N=-1
if [ "$ARM" = xpurt ]; then
  SJ=$OUT/sched/sched_$(sed -E "s/^fusedrate_([0-9]+ms_[a-zA-Z]+)$/fusedrate_\\1/" <<<"$TAG").json
  [ -s "$SJ" ] || { echo "ABORT no schedule $SJ for tag $TAG"; exit 1; }
  echo "#### gating against $SJ"
  N=$(python3 -c "import json;print(len(json.load(open('$SJ'))['dispatches']))" 2>/dev/null || echo -1)
fi
echo "#### expected_dispatches=$N"

# FQ_JID=<jid> adopts a job that is ALREADY on the queue and skips straight to
# poll+fetch+gate. A client-side interruption (e.g. an over-tight `timeout`
# around this script) kills the poller but NOT the fq job, whose results stay
# staged on the manager; resubmitting would burn a second lane slot for a run
# that already happened.
if [ -n "${FQ_JID:-}" ]; then
  JID=$FQ_JID
  echo "#### adopting already-queued job $JID (no resubmit)"
else
  scp -q -o BatchMode=yes -i $KEY "$OUT/elf/$TAG.elf" $MGR:/home/ubuntu/$TAG.elf \
    || { echo "ABORT scp"; exit 1; }
  "${SSH[@]}" $MGR "rm -rf /home/ubuntu/frtres_$TAG && mkdir -p /home/ubuntu/frtres_$TAG" </dev/null
  O=$("${SSH[@]}" $MGR "cd /home/ubuntu/fpga_queue; timeout 60 ./bin/fq submit \
    --tree /home/ubuntu/chipyard-rose --hw-config $HW --elf /home/ubuntu/$TAG.elf \
    --timeout ${FQ_TIMEOUT:-5400} --results /home/ubuntu/frtres_$TAG 2>&1 | head -3" </dev/null)
  echo "#### submit: $O"
  JID=$(grep -oE 'job [0-9]+' <<<"$O" | grep -oE '[0-9]+' | head -1)
  echo "#### jid=$JID"; [ -z "$JID" ] && { echo "ABORT no jid"; exit 1; }
fi
for i in $(seq 1 400); do
  sleep 20
  "${SSH[@]}" $MGR "cd /home/ubuntu/fpga_queue; ./bin/fq status 2>/dev/null" </dev/null \
    | grep -qE "^ *$JID " || break
done
mkdir -p $OUT/res/$TAG
scp -q -o BatchMode=yes -i $KEY -r $MGR:/home/ubuntu/frtres_$TAG/. $OUT/res/$TAG/ 2>/dev/null
UL=$(find $OUT/res/$TAG -name uartlog | head -1); echo "#### uartlog=${UL:-NONE}"

if [ -n "$UL" ]; then
  BAD=0
  # IDENTITY. fq copies from the run host's sim_slot_*/ and those survive
  # between jobs, so a cell can silently collect the PREVIOUS job's uartlog.
  if [ "$ARM" = xpurt ]; then
    S=$(grep -oE 'xpurt-runner: schedule=[^ ]+' "$UL" | head -1 | cut -d= -f2)
    if [ "$S" = "$TAG" ]; then echo "#### identity OK ($S)"
    else echo "#### IDENTITY MISMATCH: uartlog says '$S', expected '$TAG'"; BAD=1; fi
    E=$(grep -oE "entries=[0-9]+" "$UL" | head -1 | cut -d= -f2)
    if [ -n "${E:-}" ] && [ "$N" -gt 0 ] && [ "$E" != "$N" ]; then
      echo "#### INVALID: entries=$E but schedule has $N dispatches"; BAD=1; fi
    echo "#### entries=${E:-none}"
  else
    # uROS: the harness's own trace must be present and self-consistent.
    grep -qE 'MODELBLASTER_ROS_TRACE_BEGIN' "$UL" || { echo "#### INVALID: no ros_trace block"; BAD=1; }
    A=$(grep -oE 'TRACE_MAGIC_AUDIT.*' "$UL" | head -1)
    echo "#### ${A:-TRACE_MAGIC_AUDIT missing}"
    echo "#### per-net done lines:"; grep -E '^\[[a-z0-9_]+\] done' "$UL" | head -6
    grep -qE 'MODELBLASTER_RUN_INVALID' "$UL" && {
      echo "#### INVALID: harness declared MODELBLASTER_RUN_INVALID"; BAD=1; }
    grep -qE '^[0-9]+,fused_full,' "$UL" || {
      echo "#### INVALID: fused_full emitted ZERO trace rows"; BAD=1; }
    # IDENTITY for the uROS arm. The xpurt arm is pinned by
    # `xpurt-runner: schedule=<tag>`; the rclc harness prints no tag at all, so
    # a cell that silently collected the PREVIOUS job's uartlog (fq copies from
    # the run host's sim_slot_*/, which survive between jobs) would pass every
    # other gate here. Two independent discriminators, both from the harness's
    # own output:
    #   placement -- the boot banner names each net's hart and backend, which
    #                separates urosA from urosB
    #   period    -- fused's own `total iters=` equals the cell's DECLARED
    #                instance target, which separates the four cells within a
    #                placement. It doubles as the delivery check: under
    #                MICROROS_INSTANCE_WINDOW=1 fused runs to its target, so
    #                anything short means the window deadline force-closed or
    #                the trace truncated.
    echo "#### boot: $(grep -oE '\*\*\* microros_demo boot:.*' "$UL" | head -1 | cut -c1-150)"
    if [ -n "${EXP_FUSED_HART:-}" ]; then
      if grep -qE "fused_full on hart ${EXP_FUSED_HART} \(" "$UL"; then
        echo "#### placement OK (fused_full on hart $EXP_FUSED_HART)"
      else
        echo "#### IDENTITY MISMATCH: fused_full not on expected hart $EXP_FUSED_HART"; BAD=1
      fi
    fi
    if [ -n "${EXP_FUSED_INST:-}" ]; then
      FI=$(grep -E '^\[fused_full\] done' "$UL" | head -1 \
             | grep -oE 'total iters=[0-9]+' | cut -d= -f2)
      if [ "${FI:-x}" = "$EXP_FUSED_INST" ]; then
        echo "#### fused instances OK ($FI == declared $EXP_FUSED_INST)"
      else
        echo "#### INVALID: fused_full ran ${FI:-none} instances, declared $EXP_FUSED_INST"; BAD=1
      fi
    fi
  fi
  # Shared gates.
  grep -qE "FATAL: pthread_create" "$UL" && { echo "#### INVALID: pthread_create FATAL"; BAD=1; }
  grep -qE "mcause:|ZEPHYR FATAL ERROR|Faulting instruction address" "$UL" && {
    echo "#### INVALID: fault signature in uartlog"; BAD=1; }
  TR=$(grep -cE "^[0-9]+," "$UL" 2>/dev/null | head -1); TR=${TR:-0}
  [ "${TR:-0}" -eq 0 ] && { echo "#### INVALID: zero trace rows emitted"; BAD=1; }
  grep -E "\*\*\* PASSED|\*\*\* FAILED" "$UL" | head -2
  if [ "$BAD" -eq 0 ]; then echo "#### GATES OK (trace_rows=$TR)"
  else echo "#### RESULT NOT USABLE -- $TAG must be re-run"; fi
fi
"${SSH[@]}" $MGR "rm -f /home/ubuntu/$TAG.elf && rm -rf /home/ubuntu/frtres_$TAG" </dev/null \
  && echo "#### cleaned staged elf + results for $TAG" \
  || echo "#### WARN cleanup failed for $TAG"
echo "############ FQDONE $TAG ############"
