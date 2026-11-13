#!/usr/bin/env bash
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python; export PYTHONPATH=/scratch/dima/racing_mb
TAG=c12e50v2qat
$PI scripts/det_final.py outputs --tag $TAG --arm fp32 --split val > logs_final/out_${TAG}_fp32_val.log 2>&1; echo "fp32 val rc=$?"
$PI scripts/det_final.py outputs --tag $TAG --arm fp32 --split test > logs_final/out_${TAG}_fp32_test.log 2>&1; echo "fp32 test rc=$?"
scripts/det_final_all.sh $TAG pc_max_cs
# score: the QAT float model and its int8, and the int8 against the ORIGINAL v2 fp32 (copy its outputs in as fp32ref)
D=/scratch2/dima/riskybird_int8_final/det
for s in val test; do for k in hm paf; do ln -sf $D/c12e50v2/fp32_${s}_${k}.npy $D/$TAG/fp32ref_${s}_${k}.npy; done; done
$PI scripts/det_final.py score --tag $TAG --arms fp32,pc_max_cs --procs 20 2>&1 | grep -v -i warn
$PI scripts/det_final.py score --tag $TAG --arms fp32ref,pc_max_cs --ref fp32ref --suffix _vs_origfp32 --procs 20 2>&1 | grep -v -i warn
echo V2QAT_DONE
