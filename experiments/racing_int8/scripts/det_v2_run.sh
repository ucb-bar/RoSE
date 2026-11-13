#!/usr/bin/env bash
# ModelBlaster int8 on the gates_v2 (real-lens) c12_160_e50 model: fp32 + int8 arms, then scoring.
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python; export PYTHONPATH=/scratch/dima/racing_mb
TAG=c12e50v2
$PI scripts/det_final.py outputs --tag $TAG --arm fp32 --split val > logs_final/out_${TAG}_fp32_val.log 2>&1; echo "fp32 val rc=$?"
$PI scripts/det_final.py outputs --tag $TAG --arm fp32 --split test > logs_final/out_${TAG}_fp32_test.log 2>&1; echo "fp32 test rc=$?"
scripts/det_final_all.sh $TAG pc_max_cs pc_max pt_max
$PI scripts/det_final.py score --tag $TAG --arms fp32,pc_max_cs,pc_max,pt_max --procs 20 2>&1 | grep -v -i warn
$PI scripts/det_pc_vs_pt.py $TAG 2>&1 | grep -v -i warn
echo V2_DONE
