#!/usr/bin/env bash
# submit_one.sh <tag> <elf>: copy + Saturn-bug-scan the ELF, then run ONE U250 job via
# /opt/firesim-queue (runworkload-full = kill -> infrasetup -> runworkload -> kill), block, print verdict.
# Lowest priority: priority 0, and we only submit when the queue has no QUEUED/RUNNING job at all
# (CoSMo port and FireSim re-run agents go first). Waits for an idle queue without the lock,
# then holds the shared racing U250 lock (flock) for the submit until the job is terminal.
set -uo pipefail
LOCK=/scratch2/dima/riskybird_racing/u250.lock
Q="env -u HOME -u USER -u LOGNAME /opt/firesim-queue/bin/firesim-queue"
busy(){ $Q status --all 2>/dev/null | awk '$4=="QUEUED"||$4=="RUNNING"' | grep -q .; }
if [ "${U250_LOCK_HELD:-0}" != 1 ]; then
  # wait for an idle queue WITHOUT holding the shared lock (others go first), then take the lock
  while true; do
    while busy; do echo "[$(date +%T)] queue busy, waiting (lowest priority)"; sleep 120; done
    env U250_LOCK_HELD=1 flock -n -E 75 "$LOCK" "$0" "$@"; rc=$?
    [ $rc = 75 ] || exit $rc    # 75 = lock held by someone else, or queue got busy: back off 2 min, retry
    sleep 120
  done
fi
D=/scratch2/dima/rose_eval_rerun/fpga
HW=alveo_u250_firesim-dual-rocket-saturn-gemmini-fixed3-no-nic-l2-llc4mb-ddr3
tag=$1; cp "$2" $D/elfs/$tag.elf
bash $D/scan.sh $D/elfs/$tag.elf > /dev/null
if tail -4 $D/scans.log | grep -qE "e64_imm_ge16=[1-9]|A=[1-9]|B=[1-9]|C=[1-9]|nonidempotent_followers=[1-9]"; then echo "SCAN HIT, not submitting $tag"; exit 2; fi
if busy; then echo "queue became busy after taking the lock; releasing and retrying"; exit 75; fi
env -u HOME -u USER -u LOGNAME /usr/bin/python3 $D/fpga_submit.py --backend u250 --elf $D/elfs/$tag.elf --hw-config $HW \
  --tag $tag --timeout ${TIMEOUT:-1800} --project rose-eval-rerun > $D/runs/$tag.submit.log 2>&1
tail -1 $D/runs/$tag.submit.log
grep -aE "MODELBLASTER_VERIFY|PASS|FAIL|wall_clock" $D/runs/$tag/uartlog | head -4
