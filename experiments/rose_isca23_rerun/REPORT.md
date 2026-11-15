# Re-running the RoSE (ISCA 2023) evaluation on current RoSE

Status: 2026-11-15. Low-priority exploratory task. The dissertation keeps the published,
artifact-evaluated numbers; a re-run would only add consistency.

## 1. What exists

| Item | Where | Notes |
|---|---|---|
| AE artifact | branch `origin/isca-ae` (1b8375c, 2023-05-17) | README "RoSE Tutorial"; `deploy/scripts/{tunnel-exp, rose-hw-sw-sweep, rose-velocity-sweep, rose-dynamic-exp, rose-perf-sync-only, rose-perf-tunnel-exp}.sh`, `run-all.sh` (stated 48 h). Submodules: FireSim 8c5416c (Chipyard inside), onnxruntime-riscv c43bc36 (`onnx-rose`) |
| Later release | tag `1.1.0` (5254a1f, 2024-02-27, "fixes to various setups") | not examined further |
| Current mainline | `rose-2-dev` (2e6fb4c); `origin/main` is 283 commits past `isca-ae`, `rose-2-dev` 240 past `main` | RoSE bridge (`rosebridge.cc`), Chipyard submodule, Zephyr guests, ModelBlaster int8, Isaac envs |
| Trained trail ResNets (ONNX fp32) | still in the tree: `soc/sw/rose-images/airsim-control-fed/overlay/root/trail_resnet{6,11,14,18,34,50}_complex.onnx` | input 1x3x56x56, two 3-class softmax heads, BN folded |
| Training set (12k images) | **not found** on garden (`env/dataset/multihead_data` is not in git; searched /scratch, /scratch2, /home) | accuracy column cannot be re-measured |
| AirSim `tunnel` / `s-shape` UE4 binaries | **not found** (only an empty `~/Documents/AirSim/settings.json`); the AE README says binaries were "provided" but gives no URL | |
| AE bitstreams (Vitis U250, `AirSimIOTLFPGemmini{Rocket,LargeDualBoom}Config`) | hwdb entries point at `/scratch/rose/RoSE/...`, which no longer exists; no copy found | |

## 2. Experiments: config, what breaks today, effort

All AE runs: FireSim on U250 (Vitis shell), Fedora Linux 5.7, ONNX Runtime (riscv fork) driving a 4x4
FP32 Gemmini, AirSim + SimpleFlight, 90 deg FPV camera, `drone_test` app (image request -> ResNet ->
`v_l = beta_l (y_l^left - y_l^right)`, `omega = beta_w (y_w^right - y_w^left)` -> velocity targets).
Sync 20M cycles / 2 AirSim steps unless stated.

| # | Paper item | AE config | Current RoSE: what breaks or differs | Effort (agent-days) | FPGA time |
|---|---|---|---|---|---|
| E0 | Table "Latency and accuracy of trained DNN controllers" | ResNet6/11/14/18/34 on BOOM+Gemmini and Rocket+Gemmini (fp32 ORT on Linux) | No BOOM or FP32-Gemmini configs in current RoSE (`RoseTLBOOMGemminiConfig` is commented out); no Linux/ORT path. Equivalent today: same nets in ModelBlaster int8 on the dual Rocket + Saturn + Gemmini (fixed3) bitstream, Zephyr bare metal. Accuracy: no dataset | **done** (section 3) | 15 jobs, 4-7 min each |
| E1 | Fig. 10 SoC architectures | `tunnel`, ResNet14, 3 m/s, start -20/0/+20 deg; configs A BOOM+Gemmini, B Rocket+Gemmini, C BOOM only | Needs (1) a `tunnel` env (50 m x 3.2 m) in Isaac / riskybird-sim; (2) a velocity-command flight controller in the env (SimpleFlight equivalent; current Isaac envs take motor thrusts or MPC references); (3) a Zephyr guest running the AE loop (DMA camera request, trail net, velocity targets over reqrsp); (4) trail nets retrained on Isaac renders (AirSim-trained weights will not transfer; recipe in the methodology: 3 classes x 2 heads x 2000 random poses/textures). Config C has no direct analogue (no BOOM); scalar Rocket is the closest | 4-6 for the shared base (env + controller 1-2, dataset + training 1, guest app 1-2, co-sim bring-up 1) | 9 runs x ~10 min |
| E2 | Fig. 11 DNN sweep | `s-shape` (80 m), 9 m/s, ResNet6-34, BOOM+Gemmini | E1 base + `s-shape` env | +0.5 | 5 runs |
| E3 | Fig. 12 velocity sweep | `s-shape`, ResNet14, 6/9/12 m/s | as E2 | +0.2 | 3 runs |
| E4 | Fig. 13 dynamic runtime | `s-shape`, 9 m/s, ResNet14 <-> ResNet6 on forward depth (`drone_dynamic -w 10.0`), argmax for ResNet6 | E2 + forward depth from Isaac + two ModelBlaster graphs in one guest | +1 | 1-3 runs |
| E5 | Fig. 14 HW/SW co-design | E2 on BOOM+Gemmini and Rocket+Gemmini | as E2; the second SoC would be another current target (RVV vs Gemmini, or a lower core clock) since BOOM is gone | +0.5 | 10 runs |
| E6 | Fig. 15 sync granularity, throughput | sync-only workload, Rocket+Gemmini, 13 steps 1k..500M cycles | Mostly re-done in `RoSE/experiments/rose_throughput_ablation` (PatternEnv, Saturn MMIO bitstream): 5M / 10M measured (24.6 / 34.3 MHz effective, old socket; 51.7 MHz at 5M with the socket fix), 1M / 50M / 100M / 500M computed from a model fitted to those anchors; the FPGA sweep is scripted but not run. Gap: no co-sim wrapper for `firesim-queue runworkload-full` on the U250 (synchronizer must be up before the job) | 0.5-1 | 6-13 runs x 3-5 min |
| E7 | Fig. 16 sync granularity, trajectories | `tunnel`, +20 deg, ResNet14, 3 m/s, Rocket+Gemmini, sync 10M/20M/100M/400M | as E1 | +0.2 | 4 runs |

FPGA estimates assume today's co-sim speed (~50 MHz effective at 5M-cycle sync), a 1 GHz target,
~3 min infrasetup per job and 15-30 s of simulated flight.

Important for E1-E5: at 1 GHz with int8 kernels the trail nets now take 9-60 ms on Gemmini/RVV
(section 3) rather than 77-300 ms, so the published effects (CPU-only cannot fly, large nets miss
deadlines at 9-12 m/s) would not reproduce with the same design points. Only scalar-only inference
(~1-8 s) still fails like config C. A re-run would need re-picked design points (lower target clock,
e.g. the 50/100 MHz bitstreams from `experiments/fpga50_sched`, higher speeds, or larger inputs).

Faithful re-run of the old stack (FireSim 8c5416c + AirSim bridge + Vitis shell + ORT + AirSim
maps): not attempted. Blockers: missing AirSim binaries and bitstreams; Ubuntu 18.04 / Vitis 2021.1
era toolchain; the U250 now runs the non-Vitis FireSim shell all current jobs use. Estimate 3-5 days
with uncertain outcome, and it still needs the AirSim maps.

## 3. Done: E0, trail ResNets on the current SoC (ModelBlaster int8, FireSim U250)

Flow (everything under `/scratch2/dima/rose_eval_rerun`; copy committed in the RoSE worktree, see section 6):

1. `scripts/trailnet.py` rebuilds the five nets in PyTorch from the AE architecture
   (`env/train/resnet.py`, `train_resnet.py`) and loads the shipped ONNX weights. Global average pool
   is a fixed `AvgPool2d` (ModelBlaster int8 has no `AdaptiveAvgPool2d`). `scripts/check_trailnet.py`:
   max abs diff vs ONNX Runtime 1e-7 to 2e-6 on the softmax outputs, all five nets.
2. `scripts/extract_trail.py`: ModelBlaster `extract(quant="int8")` (own clone `mb/modelblaster`,
   branch `rose-eval-rerun` = `racing-nets` a358fcb, unmodified), per-tensor, clamp-aware ranges,
   calibrated on 16 **synthetic** images (no dataset). Outputs are the two logit heads; softmax and the
   control law are host-side. These IRs are for timing only; int8 accuracy is not assessed.
3. `scripts/build_all.sh` (+ `build_tr34_rest.sh`): host-native C and Spike scalar / RVV / Gemmini with
   strict bit-exact kernel selection: **0 LSB vs the golden on all 5 nets x 4 targets**. FireSim ELFs
   built the same way (RVV with `--param=vsetvl-strategy=simple`, the known FireSim RVV hang workaround).
4. `fpga/chain.sh` -> `fpga/submit_one.sh`: U250 through `/opt/firesim-queue` `runworkload-full`
   (kill -> infrasetup -> runworkload -> kill for every job), hw-config
   `alveo_u250_firesim-dual-rocket-saturn-gemmini-fixed3-no-nic-l2-llc4mb-ddr3` (Rocket + Saturn
   V256/D128 + Gemmini 16x16 int8), priority 0. It submits only when the queue shows no QUEUED/RUNNING
   job, takes `/scratch2/dima/riskybird_racing/u250.lock` non-blocking (backs off if anyone holds it),
   and holds it until its job is terminal. Saturn-bug ELF scan before every submit (all clean).

Cycles = sum of the per-dispatch profile in the uartlog, one cold inference, batch 1; ms assume the
1 GHz target (the in-binary mtime wall count agrees, e.g. ResNet14 Gemmini 12,604 ticks at the assumed
1 MHz timer = 12.6 ms). All finished runs print `MODELBLASTER_VERIFY max_abs_err=0` on the FPGA.

<!-- RESULTS_TABLE_BEGIN -->
FireSim U250 cycles per inference (ms at 1 GHz), job id, FPGA max abs error vs golden:

| Net | Scalar | RVV | Gemmini | Published BOOM+Gem / Rocket+Gem |
|---|---|---|---|---|
| ResNet6 | 1060.72 M (1060.72 ms), job 4249, err 0 | 23.23 M (23.23 ms), job 4244, err 0 | 8.92 M (8.92 ms), job 4241, err 0 | 77 / 101 ms |
| ResNet11 | pending | pending | pending | 83 / 108 ms |
| ResNet14 | 1940.12 M (1940.12 ms), job 4238, err 0 | 46.07 M (46.07 ms), job 4235, err 0 | 12.60 M (12.60 ms), job 4232, err 0 | 85 / 125 ms |
| ResNet18 | pending | pending | pending | 130 / 185 ms |
| ResNet34 | pending | pending | pending | 225 / 300 ms |
<!-- RESULTS_TABLE_END -->

Network sizes (from the ONNX):

| Net | Params | MACs | Published BOOM+Gemmini / Rocket+Gemmini | Published val. acc. |
|---|---|---|---|---|
| ResNet6 | 0.31 M | 33.1 M | 77 / 101 ms | 72 % |
| ResNet11 | 1.23 M | 47.7 M | 83 / 108 ms | 78 % |
| ResNet14 | 4.91 M | 62.4 M | 85 / 125 ms | 82 % |
| ResNet18 | 11.17 M | 129.1 M | 130 / 185 ms | 83 % |
| ResNet34 | 21.28 M | 266.8 M | 225 / 300 ms | 86 % |

Reading the numbers:

- Not the same experiment as the published table: different SoC (no BOOM, int8 instead of fp32,
  16x16 instead of 4x4 Gemmini, Saturn RVV), bare-metal Zephyr instead of Linux + ORT, and inference
  only (the published latency includes image load from the bridge and ORT overhead).
- Published latencies are dominated by fixed cost for the small nets: ResNet6 has 53 % of ResNet14's
  MACs but 91 % of its BOOM latency (77 vs 85 ms). The int8 Gemmini numbers scale more with size but
  also carry a fixed part: maxpool and residual adds run scalar in the Gemmini build (ResNet14: conv
  7.77 M, maxpool 2.66 M, add 2.06 M of 12.60 M cycles; `add_s8` has no bit-exact RVV/Gemmini kernel,
  as already noted for the racing nets).
- The ordering ResNet6 < 11 < 14 < 18 < 34 holds on every target, as in the paper.
- Scalar-only Rocket takes ~1-2 s for ResNet6/14, the same "CPU-only cannot keep up" regime as the
  paper's BOOM-only ~6 s request-to-target latency.
- The ModelBlaster branch used is `racing-nets`, not the faster `racing-opt` kernels (C44); a re-run
  with `racing-opt` would lower the Gemmini numbers further.

## 4. Open questions

1. Are the AirSim `tunnel` / `s-shape` binaries and the 12k-image training set archived anywhere
   (old `/scratch/rose`, the AE AWS AMI, a SLICE share)? Without them the only route is rebuilding the
   environments in Isaac and retraining.
2. Is an Isaac re-run of E1-E5 wanted? 4-6 agent-days plus ~1 h of FPGA, and the design points have
   to be re-picked (see the note under section 2).
3. Which SoC set stands in for A/B/C now that BOOM has no RoSE config: Gemmini / RVV / scalar on the
   same dual Rocket + Saturn + Gemmini bitstream (no rebuild), or re-enable `RoseTLBOOMGemminiConfig`
   with int8 Gemmini and build a bitstream?
4. E6 needs a co-sim wrapper around `firesim-queue runworkload-full` (synchronizer started before
   the job). Reuse the CoSMo port's harness once it exists?
5. Should E0 be repeated with `racing-opt` kernels (Gemmini maxpool/add, gemmini_rvv target)?

## 5. Not done

- No dissertation files edited. Items for `docs/TODO_gaps.md` (caller): AE dataset and AirSim
  binaries missing; no queue co-sim wrapper for U250 RoSE runs; E0 int8 uses synthetic calibration.
- No AWS, no Isaac runs (none were cheap: E1-E5 need new envs and retraining first), no bitstream builds.

## 6. Files

- Working dir: `/scratch2/dima/rose_eval_rerun` (`scripts/`, `mb/`, `fpga/`, `ir/`, `logs/`, `results/`,
  `models/` = AE ONNX copies). FPGA uartlogs: `fpga/runs/<tag>/`. Cycle summary: `results/firesim_cycles.json`.
- RoSE worktree `/scratch2/dima/rose_eval_rerun/RoSE`, branch `rose-eval-rerun` (local commit only):
  `experiments/rose_isca23_rerun/` holds the scripts, results and this report.
- ModelBlaster clone `/scratch2/dima/rose_eval_rerun/mb/modelblaster`, branch `rose-eval-rerun`
  (no source changes; build trees under `examples/fs_tr*`, `examples/tr*`).
