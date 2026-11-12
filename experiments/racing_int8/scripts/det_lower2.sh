#!/usr/bin/env bash
# chosen detector config (per-channel, max calibration): FireSim chain after the planner chain, then Spike scalar.
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
IR=ir/det_final_c12e50/pc_max
until grep -q CHAINDONE logs_final/fpga_plan.log; do sleep 60; done
TIMEOUT=7200 fpga/fpga_chain.sh $IR fsdetpcm fin_det_c12e50_pcmax rvv gemmini scalar
echo DET_CHAIN_DONE
mb/run_mb.sh $IR fdetpcm scalar native
mb/run_mb.sh $IR fdetpcm scalar spike
echo SPIKE_SCALAR_DONE
