#!/usr/bin/env bash
# host-native + Spike scalar/rvv/gemmini bit-exact checks (strict selection) for the final planner IRs.
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
for spec in "rl_img_s1/pc fpimgpc" "rl_img_s1/pc_fp16out fpimgpch" "rl_noimg/pc fpnopc" "rl_noimg/pc_fp16out fpnopch"; do
  set -- $spec; IR=ir/plan_final_$1; EX=$2
  echo "== $IR"
  mb/run_mb.sh $IR ${EX} scalar native
  mb/run_mb.sh $IR ${EX} scalar spike
  mb/run_mb.sh $IR ${EX}v rvv spike
  mb/run_mb.sh $IR ${EX}g gemmini spike
done
echo BITEXACT_PLAN_DONE
