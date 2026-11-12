#!/usr/bin/env bash
# det_final_all.sh TAG [ARMS]: IRs extracted serially, then val+test outputs per arm (2 arms at a time).
TAG=${1:-c12e50}; shift; ARMS=${*:-"pc_max pt_p9999 pc_p9999 pt_max"}
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python; export PYTHONPATH=/scratch/dima/racing_mb
mkdir -p logs_final
for a in $ARMS; do $PI scripts/det_final.py outputs --tag $TAG --arm $a --split none > logs_final/ext_${TAG}_${a}.log 2>&1; echo "extract $a rc=$?"; done
JOBS=""; for a in $ARMS; do for s in val test; do [ -f /scratch2/dima/riskybird_int8_final/det/$TAG/${a}_${s}_meta.json ] || JOBS="$JOBS $a:$s"; done; done
for j in $JOBS; do echo $j; done | xargs -P 4 -I{} bash -c 'j={}; a=${j%%:*}; s=${j##*:}; '"$PI"' scripts/det_final.py outputs --tag '"$TAG"' --arm $a --split $s --threads 8 > logs_final/out_'"$TAG"'_${a}_${s}.log 2>&1; echo "$j rc=$?"'
echo OUTPUTS_DONE
