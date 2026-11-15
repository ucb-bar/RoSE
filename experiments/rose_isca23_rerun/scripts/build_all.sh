#!/usr/bin/env bash
# Host native + Spike bit-exact checks, then FireSim ELF builds, for every trail ResNet x target.
cd /scratch2/dima/rose_eval_rerun
for d in ${DEPTHS:-6 11 14 18 34}; do
  [ $d = 6 ] || { echo "== tr$d native"; mb/run_mb.sh ir/trail$d tr$d scalar native; }
  for t in scalar rvv gemmini; do
    X=""; [ $t = rvv ] && X="EXTRA_KERNEL_CFLAGS=--param=vsetvl-strategy=simple"
    [ $d = 6 ] || { echo "== tr$d $t spike"; mb/run_mb.sh ir/trail$d tr$d$t $t spike $X; }
    echo "== tr$d $t firesim-build"; mb/run_mb.sh ir/trail$d fs_tr${d}_$t $t firesim-build $X
  done
done
echo BUILDDONE
