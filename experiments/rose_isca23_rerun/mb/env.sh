# Source me. Cross-build env for rose_eval_rerun ModelBlaster runs (same toolchain as
# RoSE/experiments/racing_int8/mb/env.sh; ModelBlaster from our own clone, branch rose-eval-rerun).
export RER=/scratch2/dima/rose_eval_rerun
export MB=$RER/mb/modelblaster
export ZCS=/scratch/dima/cleanup/zephyr-chipyard-sw
source $ZCS/tools/miniforge3/etc/profile.d/conda.sh
conda activate zephyr
export PATH=/usr/bin:$PATH
export ZEPHYR_BASE=$ZCS/zephyr_ws/zephyr
export ZEPHYR_SDK_INSTALL_DIR=$ZCS/tools-manual/zephyr-sdk-1.0.0-beta1
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export PATH=$ZEPHYR_SDK_INSTALL_DIR/gnu/riscv64-zephyr-elf/bin:$PATH
export PATH=$(find $ZEPHYR_SDK_INSTALL_DIR/hosttools/sysroots -mindepth 1 -maxdepth 1 -type d | head -1)/usr/bin:$PATH
export SPIKE=/scratch/dima/spike_timing/install/bin/spike
export PATH=$(dirname $SPIKE):$PATH
export PYTHONPATH=$RER/mb
export MAKEFLAGS=-j16 CMAKE_BUILD_PARALLEL_LEVEL=16
