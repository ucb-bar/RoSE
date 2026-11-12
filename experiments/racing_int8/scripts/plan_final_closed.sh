#!/usr/bin/env bash
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python; export PYTHONPATH=/scratch/dima/racing_mb
for dr in 0 1; do
  $PI scripts/plan_final.py closed --ckpts rl_noimg,init_noimg --arms pt,pc,pt_fp16out,pc_fp16out --dr $dr --reps 8 2>&1 | grep -v Warn
done
echo CLOSED_DONE
