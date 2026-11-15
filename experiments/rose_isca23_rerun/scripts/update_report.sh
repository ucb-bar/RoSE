#!/usr/bin/env bash
# Regenerate the results table in REPORT.md from the FPGA uartlogs.
cd /scratch2/dima/rose_eval_rerun
python3 scripts/parse_runs.py > results/firesim_table.md
python3 - <<'PY'
import re
r = open("REPORT.md").read(); t = open("results/firesim_table.md").read()
r = re.sub(r"<!-- RESULTS_TABLE_BEGIN -->.*<!-- RESULTS_TABLE_END -->",
           "<!-- RESULTS_TABLE_BEGIN -->\nFireSim U250 cycles per inference (ms at 1 GHz), job id, FPGA max abs error vs golden:\n\n" + t + "<!-- RESULTS_TABLE_END -->", r, flags=re.S)
open("REPORT.md", "w").write(r)
PY
