#!/usr/bin/env bash
# scan.sh <elf>: run the three Saturn RTL-bug scanners; appends to fpga/scans.log
T=/scratch/dima/saturn_rootcause/tools; L=/scratch2/dima/rose_eval_rerun/fpga/scans.log
e=$1; { echo "=== $(date -Is) $e sha256=$(sha256sum $e | cut -c1-16)"
for s in scan_shift.py scan_mask.py scan_elf.py; do echo "--- $s"; python3 $T/$s $e 2>&1 | tail -6; done; } | tee -a $L
