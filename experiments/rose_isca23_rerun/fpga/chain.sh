#!/usr/bin/env bash
# chain.sh [depths]: run every built trail-ResNet FireSim ELF on the U250, one job at a time.
D=/scratch2/dima/rose_eval_rerun/fpga; MB=/scratch2/dima/rose_eval_rerun/mb/modelblaster
for d in ${*:-14 6 11 18 34}; do for t in gemmini rvv scalar; do
  tag=tr${d}_$t; [ -f $D/runs/$tag/meta.json ] && grep -q '"DONE"' $D/runs/$tag/meta.json && continue
  echo "== $tag"; $D/submit_one.sh $tag $MB/examples/fs_tr${d}_$t/int8/build/${t}_firesim/zephyr/zephyr.elf
done; done; echo CHAINDONE
