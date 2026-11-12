#!/usr/bin/env bash
# integer-only cat (MB_INT8_CAT_SHARED_SCALE=1) configs: host + Spike bit-exact, then FireSim rvv/gemmini
# (after the pc_max detector chain; submit_one.sh holds the shared U250 flock).
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
until [ -f ir/plan_final_rl_img_s1/pc_cs/io.npz ]; do sleep 30; done
for spec in "ir/det_final_c12e50/pc_max_cs fdcs" "ir/plan_final_rl_img_s1/pc_cs fpcs"; do
  set -- $spec
  mb/run_mb.sh $1 $2 scalar native
  mb/run_mb.sh $1 $2 scalar spike
  mb/run_mb.sh $1 ${2}v rvv spike
  mb/run_mb.sh $1 ${2}g gemmini spike
done
echo SPIKE_CS_DONE
until grep -q DET_CHAIN_DONE logs_final/det_lower2.log; do sleep 60; done
TIMEOUT=7200 fpga/fpga_chain.sh ir/det_final_c12e50/pc_max_cs fsdcs fin_det_c12e50_pcmaxcs rvv gemmini
TIMEOUT=5400 fpga/fpga_chain.sh ir/plan_final_rl_img_s1/pc_cs fspcs fin_plan_img_pccs rvv gemmini
echo CS_CHAIN_DONE
