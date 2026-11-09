#!/usr/bin/env bash
# REAL micro-ROS (rclc) arms for the FUSEDRATE sweep, SERIAL.
#
# WHY THESE EXIST
# ---------------
# Stage 4 shipped its uROS arms as whole-model-PINNED XPU-RT schedules
# (pin_schedule.py), because harness_microros could not build FusedSensorNet at
# all: its two state-binding sites hardcoded `.input`, and fused_full at int8
# declares input0/input1/input2, so the build died with
#   error: 'model_fused_full_state_t' has no member named 'input'
# Those pinned arms carry NO rclc executor/session/timer overhead, so they are
# a LOWER BOUND on what fixed pinning costs -- generous to the baseline.
# net_input_binders.h (generated per build from the staged model.h) closes that
# hole, so these are the real rclc harness and they REPLACE the lower bound.
# The pinned cells stay as a cross-check: a real arm must cost >= its bound.
#
# SERIAL is non-negotiable: build_microros.sh wipes the shared libmicroros
# colcon state regardless of BUILD_DIR, so concurrent builds corrupt each other.
#
# THE WORKLOAD IS COPIED FROM THE XPU-RT SCHEDULES, NOT RE-CHOSEN
# ---------------------------------------------------------------
# Read out of sched/sched_fusedrate_*_cwb.json metadata, so every arm is asked
# for exactly the same thing:
#   yolov8_nano  one-shot, 1 instance   (the aperiodic anchor, metric A)
#   fused_full   period P, N instances  (200/2, 100/4, 50/8, 20/20)
#   mlp_control  period 10 ms, 40       -- 100 Hz, NOT the 20 ms the dronet
#                                          sweep used; the declared horizon is
#                                          40*10 = 2*200 = 20*20 = 400 ms
#
# MICROROS_INSTANCE_WINDOW=1 IS REQUIRED HERE, AND WAS NOT IN THE DRONET SWEEP
# ---------------------------------------------------------------------------
# The legacy rule (=0) closes the run window when the FIRST network finishes --
# the one-shot yolo. Combined with rclc timers firing first at t_init+period,
# a periodic net whose period exceeds that window fires ZERO times. In the
# dronet sweep dronet's period (5-40 ms) was always far inside the window
# (166-320 ms) so it never bit. Here fused's period reaches 200 ms against
# placement A's ~166 ms yolo makespan, which is exactly that trap. =1 closes
# the window only when EVERY net has met its OWN declared instance target,
# which is also what the XPU-RT arms ran, so the arms stay comparable.
# Metric A is unaffected: yolo's makespan is measured over yolo's own rows.
#
# CONSEQUENCE, EXPECTED AND NOT A BUG: placement A will run LONG. rclc does not
# queue a backlog for a late timer -- it fires once when the executor next
# spins -- so fused on the gemmini hart simply runs back-to-back at ~291 ms per
# instance and takes ~5.8 s of guest time to deliver the 20 instances XPU-RT
# delivers in 400 ms. That is the finding, not a defect, so the cells are given
# a longer fq timeout rather than a smaller target.
#
# TWO placements, the same tradeoff the dronet-rate sweep measured, now with a
# 291 ms / 5.0 ms model instead of a 14.1 ms / 7.5 ms one -- so the gap is far
# wider and placement A cannot meet ANY of the four requested rates:
#   A  yolo@hart2 (rvv_f16)      fused+mlp@hart0 (gemmini_q31)
#      yolo owns a hart -> ~166 ms makespan, but fused pays gemmini's 291 ms per
#      instance (harts 0/1 have NO vector unit, so its fp16 tail is scalar), so
#      it cannot meet a period below 291 ms = 3.4 Hz. Every cell asks for >=5 Hz.
#   B  yolo@hart0 (gemmini_q31)  fused+mlp@hart2 (rvv_f16)
#      fused pays only 5.0 ms (feasible past 190 Hz) but yolo now runs the
#      no-vector-unit scalar silu_s8 path and costs ~315.5 ms.
# XPU-RT splits fused per-op and needs neither compromise.
#
# BACKENDS=gemmini_q31,rvv_f16 (not ,rvv): fused_full's winning int8 config has
# an fp16 tail + fp16 lowdim head, which needs the f16 kernel set. The global
# kernel -march still has V and the fp16 extensions STRIPPED (the boot hart has
# neither) -- see rose-fp16-fpga-global-march-blocker; only the per-file kernel
# march carries them.
#
# MODELS ORDER IS LOAD-BEARING: it binds networks to NET_A/B/C and main.c
# serialises session init net_b -> net_a -> net_c, so NET_C comes up LAST.
# Rule: one-shot FIRST, then periodic nets by DESCENDING period. fused's period
# (20..200 ms) is >= mlp's 10 ms in every cell, so the order is fixed here --
# unlike the dronet sweep, where it flipped once dronet dropped below mlp's.
#
# ROS_TRACE_MAX=8192, up from the 4096 default: 20*32 fused + 40*7 mlp + 155
# yolo = 1075 rows is inside 4096, but emit_trace_block() declares a run
# INVALID rather than clamping, and headroom is free.
set -uo pipefail
R=/scratch/dima/rose-infra/RoSE
OUT=$R/experiments/fusedrate_f2
ZCS=$R/soc/sw/xpu-rt/zephyr-chipyard-sw
mkdir -p $OUT/elf $OUT/logs
MLP_P=10; MLP_N=40

# fused instances per period, straight out of the schedules (400 ms horizon)
fused_n() { case "$1" in 200) echo 2;; 100) echo 4;; 50) echo 8;; 20) echo 20;;
                         *) echo "BAD period $1" >&2; echo 0;; esac; }

CELLS="${CELLS:-A:200 A:100 A:50 A:20 B:200 B:100 B:50 B:20}"

echo "### $(date -u +%FT%TZ)  fused-rate uROS builds, SERIAL  cells=[$CELLS]"
for cell in $CELLS; do
  PL=${cell%%:*}; P=${cell##*:}
  tag="fusedrate_${P}ms_uros${PL}"
  if [ -s "$OUT/elf/$tag.elf" ]; then echo "  $tag  SKIP (elf present)"; continue; fi
  N=$(fused_n "$P"); [ "$N" -eq 0 ] && continue

  if [ "$PL" = A ]; then yb=rvv_f16;     yh=2; pb=gemmini_q31; ph=0
  else                   yb=gemmini_q31; yh=0; pb=rvv_f16;     ph=2; fi

  models="yolov8_nano,fused_full,mlp_control"; quants="int8,int8,fp32"
  pinbs="$yb,$pb,$pb"; harts="$yh,$ph,$ph"
  periods="0,$P,$MLP_P"; insts="1,$N,$MLP_N"

  t0=$SECONDS
  MODELS=$models QUANTS=$quants BACKENDS=gemmini_q31,rvv_f16 \
  PIN_BACKENDS=$pinbs PIN_HARTS=$harts PERIODS_MS=$periods \
  INSTANCES=$insts MICROROS_INSTANCE_WINDOW=1 ROS_TRACE_MAX=8192 \
  MICROROS_BROKER_HART=3 \
  MICROROS_2EXEC_BC=0 MICROROS_2EXEC_FUSE_BC=0 \
    bash $R/experiments/microros/build_microros.sh "$tag" >/dev/null 2>&1
  log=$R/experiments/microros/logs/build_$tag.log
  st=$(grep -oE 'BUILDDONE|### ABORT.*|#### ABORT.*' $log 2>/dev/null | tail -1)
  # Re-verify the silent-wrong-binary gates independently of the builder, plus
  # two that only matter here: fused_full's THREE test-input arrays must be in
  # the ELF (a harness that silently fell back to a single-input model would
  # still produce run_graph_a/b/c), and the declared instance targets must have
  # reached cmake (INSTANCES is opt-in -- a typo would silently fall back to
  # the global NET_A_MAX_ITERS cap and change what the cell measures).
  ov=$(grep -c "Merged configuration '.*firesim_chipyard_quad_hetero_q31.conf'" $log 2>/dev/null)
  iw=$(grep -c "harness_microros: instances=1;$N;$MLP_N" $log 2>/dev/null)
  NM=$(find $ZCS/tools-manual -name "riscv64-zephyr-elf-nm" 2>/dev/null | head -1)
  src=$R/experiments/microros/elf/$tag.elf
  gr=0; fu=0
  if [ -s "$src" ] && [ -n "$NM" ]; then
    gr=$($NM "$src" 2>/dev/null | grep -cE " run_graph_[abc]$")
    fu=$($NM "$src" 2>/dev/null | grep -cE "model_fused_full_test_input[0-9]$")
  fi
  if [ "$st" = BUILDDONE ] && [ "${ov:-0}" -ge 1 ] && [ "${gr:-0}" -ge 2 ] \
     && [ "${fu:-0}" -ge 3 ] && [ "${iw:-0}" -ge 1 ]; then
    cp "$src" $OUT/elf/$tag.elf
    printf "  %-26s OK    %3ds  overlay=%s run_graph=%s fused_in=%s inst=1,%s,%s periods=%s harts=%s bs=%s\n" \
           "$tag" $((SECONDS-t0)) "$ov" "$gr" "$fu" "$N" "$MLP_N" "$periods" "$harts" "$pinbs"
  else
    printf "  %-26s FAIL  %3ds  st=%s overlay=%s run_graph=%s fused_in=%s instances_seen=%s\n" \
           "$tag" $((SECONDS-t0)) "$st" "${ov:-0}" "${gr:-0}" "${fu:-0}" "${iw:-0}"
    grep -oE "error: .{0,90}" $log 2>/dev/null | sort -u | head -4
  fi
done
echo "### FUSEDRATE UROS BUILD DONE $(date -u +%FT%TZ)"
