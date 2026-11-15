#!/usr/bin/env bash
# run_mb.sh <ir_dir> <example_name> <target> <runner> [VAR=val ...]   (copy of racing_int8/mb/run_mb.sh)
# runner: native | spike | firesim-build. Strict bit-exact kernel selection by default.
set -uo pipefail
IR=$(readlink -f "$1"); EX=$2; T=$3; RN=$4; shift 4
source /scratch2/dima/rose_eval_rerun/mb/env.sh >/dev/null
for kv in "$@"; do export "$kv"; done
cd $MB
rm -rf examples/$EX/int8/generated examples/$EX/int8/cache examples/$EX/int8/build/${T}${RN/firesim-build/_firesim}
mkdir -p examples/$EX/int8/generated
cp "$IR"/{graph.json,weights.npz,io.npz} examples/$EX/int8/generated/
export REPO_ROOT=$MB MODEL_NAME=${MODEL_NAME:-racing} EXAMPLE_NAME=$EX QUANT=int8 TARGET=$T BACKEND=reference
export MB_DRIFT_ATOL=${MB_DRIFT_ATOL:-0} MAX_ACCURACY_CLASS=${MAX_ACCURACY_CLASS:-bit_exact}
export SPIKE_TIMEOUT=${SPIKE_TIMEOUT:-7200}
case $T in gemmini*) export MODELBLASTER_GEMMINI_CONFIG=${MODELBLASTER_GEMMINI_CONFIG:-DefaultGemminiConfig} MODELBLASTER_GEMMINI_LIB_DIR=${MODELBLASTER_GEMMINI_LIB_DIR:-/scratch/dima/rose-infra/RoSE/experiments/racing_int8/mb/gemmini_float_lib};; esac
case $RN in
  native) export RUNNER=native ;;
  spike) export RUNNER=spike ;;
  firesim-build) export RUNNER=firesim STOP_AFTER=build ;;
esac
mkdir -p $RER/logs; LOG=$RER/logs/mb_${EX}_${T}_${RN}.log
bash examples/racing/run.sh > $LOG 2>&1; rc=$?
echo "rc=$rc log=$LOG"
grep -aE "MODELBLASTER_VERIFY|in-binary|^PASS|^FAIL|ELF:|Error|error:|cycles" $LOG | tail -8
