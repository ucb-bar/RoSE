#!/usr/bin/env bash
# submit_one.sh <tag> <elf>: copy the ELF, scan it, submit ONE U250 job (queue does
# infrasetup + runworkload), block, print the in-binary verdict. Never run two at once.
# Holds /scratch2/dima/riskybird_racing/u250.lock for the whole submit (shared with the other
# racing agents' FPGA submits, coordinator rule 2026-11-12), so at most one of our runworkloads is queued.
set -uo pipefail
LOCK=/scratch2/dima/riskybird_racing/u250.lock
if [ "${U250_LOCK_HELD:-0}" != 1 ]; then exec env U250_LOCK_HELD=1 flock "$LOCK" "$0" "$@"; fi
D=/scratch/dima/rose-infra/RoSE/experiments/racing_int8/fpga; HW=alveo_u250_firesim-dual-rocket-saturn-gemmini-fixed3-no-nic-l2-llc4mb-ddr3
tag=$1; cp "$2" $D/elfs/$tag.elf
$D/scan.sh $D/elfs/$tag.elf > /dev/null
if tail -4 $D/scans.log | grep -qE "e64_imm_ge16=[1-9]|A=[1-9]|B=[1-9]|C=[1-9]|nonidempotent_followers=[1-9]"; then echo "SCAN HIT, not submitting $tag"; exit 2; fi
/usr/bin/python3 $D/fpga_submit.py --backend u250 --elf $D/elfs/$tag.elf --hw-config $HW --tag $tag --timeout ${TIMEOUT:-3600} --project racing-int8 > $D/runs/$tag.submit.log 2>&1
tail -1 $D/runs/$tag.submit.log
grep -aE "MODELBLASTER_VERIFY|PASSED|FAILED" $D/runs/$tag/uartlog | head -3
