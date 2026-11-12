#!/usr/bin/env bash
# detector per-channel IRs: host + Spike bit-exact, then (after the planner chain) the FireSim chain.
cd /scratch/dima/rose-infra/RoSE/experiments/racing_int8
IR=ir/det_final_c12e50/pc_p9999
mb/run_mb.sh $IR fdetpc scalar native
mb/run_mb.sh $IR fdetpcv rvv spike
mb/run_mb.sh $IR fdetpcg gemmini spike
mb/run_mb.sh ir/det_final_c12e50/pc_max fdetpcmv rvv spike
mb/run_mb.sh ir/det_final_c12e50/pc_max fdetpcmg gemmini spike
echo SPIKE_FAST_DONE
until grep -q CHAINDONE logs_final/fpga_plan.log; do sleep 60; done
TIMEOUT=7200 fpga/fpga_chain.sh $IR fsdetpc fin_det_c12e50_pc rvv gemmini scalar
echo DET_CHAIN_DONE
mb/run_mb.sh $IR fdetpc scalar spike
echo SPIKE_SCALAR_DONE
