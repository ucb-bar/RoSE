#!/usr/bin/env bash
cd /scratch2/dima/rose_eval_rerun
echo "== tr34 scalar firesim-build"; mb/run_mb.sh ir/trail34 fs_tr34_scalar scalar firesim-build
for t in rvv gemmini; do
  X=""; [ $t = rvv ] && X="EXTRA_KERNEL_CFLAGS=--param=vsetvl-strategy=simple"
  echo "== tr34 $t spike"; mb/run_mb.sh ir/trail34 tr34$t $t spike $X
  echo "== tr34 $t firesim-build"; mb/run_mb.sh ir/trail34 fs_tr34_$t $t firesim-build $X
done
echo BUILDDONE
