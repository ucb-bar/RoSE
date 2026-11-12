#!/usr/bin/env bash
# extra seeds for the state-only closed loop (after plan_final_closed.sh)
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
until grep -q CLOSED_DONE logs_final/plan_closed.log; do sleep 30; done
PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python; export PYTHONPATH=/scratch/dima/racing_mb
for seed in 124 125; do for dr in 0 1; do
  $PI scripts/plan_final.py closed --ckpts rl_noimg,init_noimg --arms pt,pc --dr $dr --reps 8 --seed $seed 2>&1 | grep -v Warn
done; done
echo CLOSED2_DONE
