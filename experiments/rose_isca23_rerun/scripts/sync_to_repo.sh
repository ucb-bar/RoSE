#!/usr/bin/env bash
# Copy scripts/results/report into the RoSE worktree (branch rose-eval-rerun) and commit locally.
S=/scratch2/dima/rose_eval_rerun; D=$S/RoSE/experiments/rose_isca23_rerun
mkdir -p $D/{scripts,mb,fpga,results}
cp $S/REPORT.md $D/; cp $S/scripts/*.py $S/scripts/*.sh $D/scripts/; cp $S/mb/env.sh $S/mb/run_mb.sh $D/mb/
cp $S/fpga/*.sh $S/fpga/fpga_submit.py $S/fpga/scans.log $D/fpga/; cp $S/results/* $D/results/
mkdir -p $D/fpga/runs; for r in $S/fpga/runs/*/; do t=$(basename $r); mkdir -p $D/fpga/runs/$t; cp $r/meta.json $r/uartlog $D/fpga/runs/$t/ 2>/dev/null; done
cd $S/RoSE && git add experiments/rose_isca23_rerun && git -c user.name="Dima Nikiforov" commit -q -m "${1:-rose_isca23_rerun: RoSE ISCA 2023 re-run study, trail ResNets on current SoC}

Claude-Session: https://claude.ai/code/session_01MXG8npYfMQfxxNaiSxjXqy" && git log --oneline -1
