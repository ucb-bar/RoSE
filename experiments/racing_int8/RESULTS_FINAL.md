# racing_int8, final checkpoints (2026-11-12): int8 in ModelBlaster numerics, per-tensor vs per-channel

Dima's decision (Q50, 2026-11-12): deploy int8 **per-channel**, evaluated in ModelBlaster numerics. This file repeats
parts A and B (`RESULTS.md`, `RESULTS_B.md`, early weights) on the final checkpoints. Every int8 number below is ModelBlaster's
own `extract(quant="int8")` IR executed bit-exactly by `scripts/mb_int8.run_ir`. Each IR passes `check_golden`
(run_ir == the extractor's io.npz golden, byte for byte). Nothing here is a performance claim except the FireSim
rows. Spike is functional only.

Scripts: `scripts/det_final.py` (detector outputs / host fake-quant / scoring / agreement), `scripts/det_final_all.sh`,
`scripts/det_pc_vs_pt.py`, `scripts/plan_final.py` (planner open + closed loop), `scripts/plan_final_closed*.sh`,
`scripts/plan_closed_table.py`, `scripts/bitexact_plan.sh`, `scripts/det_lower2.sh`. IRs: `ir/det_final_c12e50/<arm>/`,
`ir/plan_final_<ckpt>/<arm>/`. Results: `results/det_final_c12e50*.json`, `results/plan_final_open.json`,
`results/plan_final_closed.jsonl` (+ `_table.md`). Raw network outputs (int8 codes + scales, fp32):
`/scratch2/dima/riskybird_int8_final/det/c12e50/`.

## Verdict

* **Detector (gatenet_c12_160_e50, gates_v1 test, 13,700 frames): int8 is sensible, and per-channel PTQ is enough (no QAT).**
  Per-channel weights with max calibration over 32 train frames (`pc_max`) and the threshold re-tuned on val (0.35 vs fp32's 0.325):
  test F1 0.708 vs fp32 0.722, **ΔF1 -0.014 [95 % CI -0.017, -0.010]**
  (cluster bootstrap over the 11 test shards; frame bootstrap -0.017, -0.010). That is under the 0.02 QAT trigger.
  The loss is recall (-0.025) at unchanged precision (+0.008 [-0.000, +0.015]). Geometry is unchanged: corners
  move by a median 0.09 px (p90 0.23 px), and PnP gate position moves by a median 4.8 mm (range 0.18 %).
  Per-channel vs per-tensor makes no practical difference on this model: pc_max - pt_max ΔF1 +0.002 [-0.003, +0.008]
  (each at its own tuned threshold). p99.99 calibration does not help (pc_p9999 - pc_max -0.001 [-0.003, +0.001]) and
  it moves corners more (p90 1.25 px vs 0.23 px). **Config: per-channel dense weights, max calibration (32 train frames),
  heatmap threshold 0.35.** If you keep the fp32 threshold 0.3, every int8 arm loses about 0.04-0.05 precision
  and gains no recall: re-tuning the threshold is required.
* **Planner: int8 is sensible, and per-channel is the better choice in closed loop.** Open loop (planner_bc_v1 test,
  1,419 frames), per-channel tuple outputs cost +0.4 to +1.2 cm ADE across the five trained checkpoints. They pick the
  same hypothesis as fp32 86-93 % of the time. State-only fast-sim closed loop (rl_noimg, 3 seeds x 232 held-out
  episodes): per-channel gives success Δ +0.006 [-0.019, +0.026] (DR off) and +0.022 [-0.006, +0.050] (DR on).
  Per-tensor gives **-0.042 [-0.079, -0.009]** with DR off. fp16 output Linears raise open-loop agreement
  (+2-4 points) but do not help in closed loop (1 seed). They also leave one fp16 ULP (6e-8) off bit-exact on the
  state-only net, so drop them. **Config: int8 per-channel, (cost, traj) as two graph outputs, all int8.**
* **Lowering:** both chosen per-channel configs are 0 LSB on host x86, Spike scalar/RVV/Gemmini and FireSim U250.
  The cost of per-channel is on RVV: the per-channel conv has no tiled `vsmul/vnclip` kernel, so it runs the `direct`
  algorithm. The image planner then takes 35.5 M RVV cycles vs 16.7 M for per-tensor on the early planner (2.1x).
  On Gemmini, per-channel costs 10.7 M vs 9.9 M.

## Integer-only audit (Dima, 2026-11-12: no float between int8 layers)

Generated graphs and kernels (`examples/<ex>/int8/generated/<target>/{kernels.c,model.c}`), both networks, all targets:
* BatchNorm: folded into the convs at extract (`bn_conv_fuse=11`). No float BN op in any graph.
* conv2d_s8[_pc] / linear_s8[_pc]: int32 accumulate, then integer requantise (Q0.31 multiplier + shift, per output
  channel for _pc, RNU rounding). The Gemmini conv/matmul is called with identity `scale_acc_t`/`acc_scale_t` (the only
  float-typed tokens left) and `full_C` raw int32 drain, so the requantise is integer on the CPU. ReLU is fused into
  the producer's clamp. upsample_nearest is a byte copy.
* **Float found: `catN_c1_s8` (the detector's 3 U-Net skips, the image planner's [img_fc, st_fc] cat).** It
  requantises each input to the output scale in float at runtime on every target: scalar `roundf((q*s_i)/s_out)`,
  RVV `vfcvt/vfmul/vfcvt`, Gemmini a LUT built at runtime with `roundf`. The golden defines it the same way. That is a
  float dequant/requant round trip between int8 layers.
  **Fixed (ModelBlaster racing-nets a358fcb, opt-in `MB_INT8_CAT_SHARED_SCALE=1`):** every cat input gets the cat's
  (largest) range, walked back through ReLU / upsample / view to the producing conv/linear. Each producer then
  requantises straight onto the shared scale with its integer multiplier + shift, and the cat lowers to the new
  `catN_c1_s8_copy` op, a byte copy. Accuracy is unchanged:
  detector `pc_max_cs` ΔF1 -0.014 [-0.019, -0.010] (vs pc_max -0.014), corner shift p90 0.22 px, PnP Δpos median
  4.3 mm. Image planner `pc_cs`: rl_img_s1 ΔADE +1.21 cm, agreement 0.926 (pc: +1.22 cm, 0.922); init_img +0.80 cm,
  0.924; rl_img_s0_it1600 +0.26 cm, 0.925. The state-only planner has no cat (already integer-only). Both
  integer-only IRs are 0 LSB on host / Spike scalar / RVV / Gemmini. After the fix, the generated kernels.c and
  model.c have no float arithmetic (only `#include <float.h>` and the Gemmini identity-scale arguments).
* fp16 output Linears (`*_fp16out`): `cast_i8_to_f16` + `linear_f16` at the head is a dequantise into float. Allowed
  by Dima only if shown necessary, and it is **not** necessary. It raises open-loop hypothesis agreement by 2-4
  points, but closed loop shows no benefit: rl_noimg DR off pc_fp16out -0.043 [-0.103, +0.000] vs pc +0.006, one
  seed. It is also not bit-exact on the state-only net (1 fp16 ULP). Not recommended.
* Outside the graph: the input quantisation (uint8 pixel -> int8 code, `round(p * 127 / 255)` here, computable
  exactly in integer arithmetic, since no ties occur) and the output dequantisation for host post-processing
  (heatmap sigmoid / PAF decode / PnP; trajectory scaling). These are pre/post-processing, not between layers.

**Deployable configs (integer-only):** detector = per-channel, max calibration (32 train frames), shared-scale cat
(`ir/det_final_c12e50/pc_max_cs`), heatmap threshold 0.35. Planner = per-channel, tuple outputs, shared-scale cat
(`ir/plan_final_<ckpt>/pc_cs`; state-only: `pc`).

## Detector

Checkpoint `/scratch2/dima/riskybird_detector/final/gatenet_c12_160_e50/gatenet_c12_160_e50.pt` (97.5 MMAC, 160x128,
split head). The graph returns the tuple (heatmap logits, PAFs), so it has two int8 output scales (hm 0.069, paf 0.012).
The detector agent's own decode / match / PnP (`gates.det.post`, `gates.det.evaluate.match`) are used, with the same
definitions as `gates.det.evaluate.run`. Calibration uses random gates_v1 TRAIN frames (rng 1, the frames
`gates/det/quant.py` uses). Each arm's threshold is chosen as max F1 over 0.15-0.70 on the whole val split
(9,700 frames). Test = 13,700 frames, 7,960 detectable gates. Deltas are paired on the same frames. The first CI is
the cluster bootstrap over test shards (11 clusters, 2,000 draws); `results/det_final_c12e50.json` also has the frame
bootstrap and per-family values.

| arm | thr (val) | recall | precision | F1 | corner px med | PnP pos med (m) | range rel med | ΔF1 vs fp32 [95 % CI] | Δrecall | Δprecision | corner shift med / p90 (px) | PnP Δpos med (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 0.325 | 0.638 | 0.832 | 0.722 | 2.21 | 0.096 | 0.041 | | | | | |
| pt_max (MB default) | 0.325 | 0.638 | 0.790 | 0.706 | 2.20 | 0.096 | 0.041 | -0.016 [-0.020, -0.013] | +0.000 | -0.041 [-0.048, -0.036] | 0.10 / 0.28 | 5.8 |
| **pc_max** | 0.35 | 0.613 | 0.839 | 0.708 | 2.13 | 0.095 | 0.041 | **-0.014 [-0.017, -0.010]** | -0.025 | +0.008 [-0.000, +0.015] | 0.09 / 0.23 | 4.8 |
| pt_p9999 (128 cal) | 0.35 | 0.617 | 0.836 | 0.710 | 2.18 | 0.099 | 0.042 | -0.012 [-0.015, -0.009] | -0.021 | +0.004 | 0.14 / 1.37 | 11.6 |
| pc_p9999 (128 cal) | 0.35 | 0.613 | 0.836 | 0.707 | 2.18 | 0.098 | 0.042 | -0.014 [-0.017, -0.012] | -0.025 | +0.005 | 0.12 / 1.25 | 10.4 |

By family (pc_max, tuned): flight ΔF1 -0.015 [-0.019, -0.011] (F1 0.802 vs 0.817), general -0.013 [-0.021, -0.007]
(0.585 vs 0.598). At the fp32 threshold 0.3, the precision loss is -0.041 (pc_max) to -0.048 (pt_max) and recall is
unchanged. Direct per-channel vs per-tensor (`results/det_final_c12e50_pc_vs_pt.json`): pc_max - pt_max +0.002
[-0.003, +0.008]; pc_p9999 - pt_p9999 -0.003 [-0.005, -0.000].

QAT not run: per-channel PTQ loses 0.014 F1 (< 0.02). The CI does exclude 0, so a short per-channel QAT
(`scripts/qat_det.py`, adapted to the tuple head and per-channel weights) could recover part of it if needed.

### Host fake-quant (gates/det/quant.py) vs ModelBlaster

| | host fake-quant | ModelBlaster (bit-exact) |
|---|---|---|
| per-tensor, max, 32 cal: ΔF1 (tuned) | -0.017 [-0.019, -0.015] (host_pt) | -0.016 [-0.020, -0.013] (pt_max) |
| per-channel + p99.99, 128 cal: ΔF1 (tuned) | -0.017 [-0.022, -0.012] (host_pc) | -0.014 [-0.017, -0.012] (pc_p9999) |
| F1 at thr 0.3 (METRICS.md's operating point) | 0.699 / 0.703 | 0.698 (pt_max) / 0.705 (pc_p9999) |

The host scheme agrees with ModelBlaster's golden at the task level, within the CIs. METRICS.md's host numbers
(int8 0.699, int8_pc 0.703 at thr 0.3) are therefore a fair proxy. Raw outputs (per-tensor, test): heatmap logits
differ by a mean 0.053 (0.76 LSB of the 0.069 output scale), p99 0.24, max 0.93. The heatmap's 0.3 decision flips on
5e-5 of pixels. PAFs differ by a mean 0.0018 (0.15 LSB). Per-channel + p99.99 (host_pc vs pc_p9999): heatmap logits differ by a mean 0.052 (1.0 LSB), max 1.54; 0.3 flips on 7e-5 of pixels. The per-layer activation scales agree within 2.1 %
(host max-abs vs MB clamp-aware ranges). Where the rest of the gap comes from:
1. ModelBlaster's `cat2_c1_s8` requantises both inputs to one output scale, the larger one. The e3 skip goes from
   0.047 to 0.066 (1.4x coarser) and the e0 skip from 0.068 to 0.086. The host passes each input on its own grid.
2. ModelBlaster uses a fixed-point multiplier/shift requantise with round-half-away and int32 bias. The host uses float
   rescale, `torch.round` (half-even) and float bias.
3. p99.99 differs in definition: ModelBlaster pools |x| over all calibration frames (20k-sample strided subsample per
   frame), while the host takes the mean of per-frame percentiles.

## Planner

Checkpoints: `rl_noimg` (stage-7 state-only RL, `eval/ckpts/rl_noimg_s0_final.pt`), `init_noimg` (its DAgger init),
`rl_img_s1` (image RL, final), `rl_img_s0_it1600` (image RL, pre-collapse), `init_img` (image DAgger init). All are size S
(29.8 MMAC with image) and return `(cost, traj)` as a tuple, so each gets its own output scale. Calibration: 32
planner_bc_v1 TRAIN frames (image + state).

Open loop (`results/plan_final_open.json`): planner_bc_v1 test, 1,419 frames, held-out scenes. ADE/FDE of the argmin
hypothesis vs the stand-in expert label (for RL checkpoints, the label is not their target; read the deltas). CIs are
the cluster bootstrap over the 20 test jobs.

| ckpt | fp32 ADE / FDE (m) | arm | ΔADE (cm) [CI] | ΔFDE (cm) [CI] | argmin agreement [CI] | chosen-traj Δ ADE (cm) |
|---|---|---|---|---|---|---|
| rl_noimg | 0.449 / 0.562 | pt | +1.00 [+0.67, +1.30] | -0.56 [-1.15, +0.03] | 0.835 [0.807, 0.862] | 8.2 |
| | | **pc** | +0.68 [+0.48, +0.87] | +0.12 [-0.35, +0.76] | 0.864 [0.843, 0.885] | 7.1 |
| | | pc_fp16out | +0.42 [+0.19, +0.64] | +0.73 [+0.24, +1.26] | 0.901 [0.885, 0.917] | 4.7 |
| init_noimg | 0.248 / 0.457 | pt | +1.42 [+1.12, +1.64] | +1.93 [+1.33, +2.52] | 0.846 | 7.0 |
| | | **pc** | +1.06 [+0.79, +1.33] | +1.03 [+0.56, +1.58] | 0.862 | 6.1 |
| rl_img_s1 | 0.375 / 0.570 | pt | +1.06 [+0.69, +1.53] | +1.51 [+0.44, +2.71] | 0.925 [0.908, 0.941] | 7.4 |
| | | **pc** | +1.22 [+0.88, +1.52] | +1.10 [+0.10, +2.02] | 0.922 [0.907, 0.935] | 7.3 |
| | | pc_fp16out | +0.79 [+0.45, +1.12] | +0.98 [+0.12, +1.74] | 0.938 | 5.0 |
| rl_img_s0_it1600 | 0.444 / 0.570 | pt | +0.35 | +0.54 | 0.922 | 7.3 |
| | | **pc** | +0.40 [+0.12, +0.63] | +0.34 [-0.50, +1.19] | 0.925 | 7.0 |
| init_img | 0.265 / 0.492 | pt | +1.04 | +1.28 | 0.913 | 6.4 |
| | | **pc** | +0.88 [+0.63, +1.13] | +1.11 [+0.46, +1.85] | 0.931 [0.918, 0.945] | 5.9 |

Median cost gap between the best two hypotheses is 0.016-0.022. Disagreements are near-ties, which is why the
trajectory moves by only ~6-8 cm.

Closed loop: state-only planners in the vectorised fast sim with `rl/evaluate.py`'s protocol (29 held-out arena
layouts x 8 reps, official starts, deterministic, same DR draws per policy). The int8 network is substituted bit-exactly.
Seeds 123, 124 and 125 give 696 episodes per row (fp16out rows: seed 123 only, 232). CIs are the cluster bootstrap over
layouts (`scripts/plan_closed_table.py`, `results/plan_final_closed_table.md`). fp32 reproduces FINAL.md (rl_noimg DR off 0.737
on seed 123 vs 0.74).

| ckpt | DR | arm | success | paired Δsuccess [95 % CI] | paired Δlap (s) [CI] |
|---|---|---|---|---|---|
| rl_noimg | off | fp32 | 0.721 | | |
| | | pt | 0.680 | **-0.042 [-0.079, -0.009]** | +0.01 [-0.01, +0.04] |
| | | **pc** | 0.727 | +0.006 [-0.019, +0.026] | +0.03 [+0.01, +0.05] |
| rl_noimg | on | fp32 | 0.547 | | |
| | | pt | 0.543 | -0.004 [-0.023, +0.014] | +0.02 [-0.01, +0.04] |
| | | **pc** | 0.569 | +0.022 [-0.006, +0.050] | +0.02 [+0.00, +0.04] |
| init_noimg | off | fp32 | 0.501 | | |
| | | pt | 0.513 | +0.011 [-0.001, +0.029] | +0.07 [+0.03, +0.11] |
| | | **pc** | 0.481 | -0.020 [-0.047, +0.001] | -0.03 [-0.05, -0.01] |
| init_noimg | on | fp32 | 0.470 | | |
| | | pt | 0.467 | -0.003 [-0.022, +0.011] | +0.11 [+0.09, +0.15] |
| | | **pc** | 0.467 | -0.003 [-0.016, +0.010] | +0.01 [-0.04, +0.10] |

Not run: image-planner closed loop (needs rendering; Isaac / vecenv tiled cameras were busy with gates_v2 rendering).

## Lowering: bit-exactness and FireSim U250 cycles

Strict selection (`MB_DRIFT_ATOL=0 MAX_ACCURACY_CLASS=bit_exact`). The in-binary `MODELBLASTER_VERIFY` is compared
against the golden. Bitstream, clock and queue are as in RESULTS_B.md (fixed3 dual Rocket + Saturn V256/D128 + Gemmini 16x16; 1 GHz
target, timer 1 MHz ASSUMED; `runworkload-full`, i.e. infrasetup before every runworkload, one job at a time).

| IR | host x86 | Spike scalar | Spike rvv | Spike gemmini | FireSim rvv | FireSim gemmini | FireSim scalar |
|---|---|---|---|---|---|---|---|
| detector c12_160_e50 pc_max | 0 | 0 | 0 | 0 | 0 (job 4114) | 0 (job 4115) | 0 (job 4116) |
| **detector c12_160_e50 pc_max_cs (integer-only cat)** | 0 | 0 | 0 | 0 | 0 (job 4117) | 0 (job 4119) | |
| **planner rl_img_s1 pc_cs (integer-only cat)** | 0 | 0 | 0 | 0 | **HANG** (jobs 4122, 4126: no output after the harness banner, killed at timeout) | 0 (job 4124) | |
| detector c12_160_e50 pc_p9999 | 0 | | 0 | 0 | | | |
| planner rl_img_s1 pc (tuple) | 0 | 0 | 0 | 0 | 0 (job 4111) | 0 (job 4112) | 0 (job 4113) |
| planner rl_img_s1 pc_fp16out | 0 | 0 | 0 | 0 | | | |
| planner rl_noimg pc | 0 | 0 | 0 | 0 | | | |
| planner rl_noimg pc_fp16out | 6e-8 (1 fp16 ULP) | 6e-8 | 6e-8 | 6e-8 | | | |

Kernel picks (strict): conv2d_s8_pc uses RVV `direct` (rvv) and `gemmini_im2col_full_C` (gemmini); linear_s8_pc uses RVV
`direct` and `gemmini_tiled_matmul`; cat2 uses RVV `direct` and the `per_input_lut` CPU LUT; upsample uses RVV `direct`
and `row_replicate`. fp16 ops (cast_i8_to_f16, linear_f16) fall back to the scalar reference on every target. All
FireSim ELFs were scanned before submission (`fpga/scans.log`).

FireSim cycles (one cold inference, batch 1):

| network (MACs) | scalar | RVV | Gemmini | per-tensor (RESULTS_B, early weights): RVV / Gemmini |
|---|---|---|---|---|
| detector c12_160_e50 per-channel, float cat (97.5 M) | 2,480,547,100 | 123,799,119 | 35,061,837 | 62.1 M / 31.6 M (scalar 3.32 G) |
| detector c12_160_e50 per-channel, integer cat (pc_max_cs) | | 125,568,534 | 35,309,608 | |
| planner S image rl_img_s1 per-channel, integer cat (pc_cs) | | hang (see below) | 10,663,622 | |
| planner S image, rl_img_s1 per-channel (29.8 M) | 734,999,315 | 35,536,302 | 10,735,208 | 16.7 M / 9.9 M (scalar 981 M) |

Detector (pc_max) breakdown: RVV conv 98.8 %, upsample 0.8 %, cat 0.4 %; Gemmini conv 89.9 %, upsample 5.1 %, cat (LUT) 5.0 %.
Planner breakdown: RVV conv2d_s8_pc 98.2 %, linear 1.8 %; Gemmini conv 97.8 %, linear 1.8 %, cat 0.4 %.

**Per-channel on RVV is slower because of the kernel.** The per-tensor RVV conv is the tiled `rvv_vsmul_vnclip`
(OC-vectorised, scalar multiplier). The per-channel conv only has `rvv_conv2d_s8_pc_direct`, which drains the int32 accumulators and
requantises per OC in scalar code. A tiled per-channel variant (`vsmul_vv` / `vnclip_wv` with per-lane
multiplier/shift vectors) would close most of the gap; not written here.

**Open: FireSim RVV hang of the integer-cat image planner (`pc_cs`).** It hangs twice (jobs 4122 at 5400 s, 4126 at
1200 s; normal runtime 6.5 min). The uartlog stops after `modelblaster harness: model=pc_cs ... PROFILE_ITER 0 WARMUP`, so
no op finished timing and the hanging op is unknown. The same IR is 0 LSB on Spike rvv and passes on FireSim Gemmini
(job 4124). The detector's integer-cat RVV build passes (job 4117), and the float-cat planner RVV build (`pc`, job 4111)
passes. The two RVV builds differ only in the cat kernel (scalar byte-copy `catN_c1_s8_copy`, no vector instructions,
checked in the disassembly, vs the float RVV cat) and in img_fc's requantise parameters (shifts 9-11 vs 7-10, same
kernel branch). All three Saturn scanners are clean. Next step: an RVV build with per-op progress prints (or the
scalar/rvv split of the planner ops) to find the stalling op. Until then the deployable planner on the RVV target
has no FireSim cycle count. Expected ~35.5 M cycles, since the cat is 17 k cycles of 35.5 M in `pc`.

## Detector v2 (gates_v2, real 87 deg barrel-distorted lens) in ModelBlaster numerics

Model: `gatenet_c12_160_e50_v2` (Job B; trained on gates_v2 train incl. the rollout family; copy of best.pt in
`/scratch2/dima/riskybird_int8_final/det/c12e50v2/`). Test = gates_v2 test (15,895 frames, 15,064 detectable gates;
flight 6,647, general 5,477, rollout 2,940), threshold re-tuned per arm on gates_v2 val (11,717 frames), PnP with the
lens distortion (`rec["dist"]`). Calibration: 32 random gates_v2 TRAIN frames. CIs: cluster bootstrap over test shards.

| arm | thr (val) | recall | precision | F1 | ΔF1 vs fp32 [95 % CI] | flight ΔF1 | general ΔF1 | rollout ΔF1 | corner shift med / p90 (px) | PnP Δpos med (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 0.375 | 0.660 | 0.874 | 0.752 | | (F1 0.808) | (0.588) | (0.886) | | |
| pt_max | 0.375 | 0.656 | 0.835 | 0.735 | -0.017 [-0.021, -0.014] | -0.019 | -0.013 | -0.024 | 0.13 / 0.38 | 9.6 |
| pc_max | 0.375 | 0.655 | 0.839 | 0.736 | -0.017 [-0.020, -0.014] | -0.018 | -0.012 | -0.025 | 0.11 / 0.28 | 7.8 |
| **pc_max_cs** (deployable, integer-only) | 0.375 | 0.654 | 0.839 | 0.735 | **-0.018 [-0.021, -0.015]** | -0.018 [-0.021, -0.016] | -0.014 [-0.019, -0.010] | **-0.025 [-0.028, -0.021]** | 0.10 / 0.27 | 7.4 |

pc_max - pt_max +0.001 [-0.002, +0.003]; pc_max_cs - pc_max -0.001 [-0.002, +0.001]. The int8 loss is precision
(-0.035 overall, -0.045 on the rollout family) at unchanged recall: int8 lifts heatmap peaks above the threshold. The
deployable IR `ir/det_final_c12e50v2/pc_max_cs` is 0 LSB on host / Spike rvv / Spike gemmini (same architecture as v1,
so the v1 FireSim cycles apply). The rollout slice crosses the ~0.02 QAT trigger, so a per-channel QAT was run
(below).

### Per-channel QAT of the v2 detector (`scripts/qat_pc.py`)

4 epochs (lr 2e-4 cosine, 23 s/epoch on the TITAN RTX) fine-tuning the v2 model in the deployed scheme: BN folded,
per-channel STE weights, STE activations, the 3 U-Net cat groups sharing one scale, ranges frozen in the last epoch.
The model then went back through ModelBlaster's extract (pc_max_cs, recalibrated, 32 v2 train frames;
`ir/det_final_c12e50v2qat/pc_max_cs`, float module `/scratch2/dima/riskybird_int8_final/det/qat_pc_v2/qat_float.pt`).

| | thr | F1 all | flight | general | rollout | ΔF1 vs original v2 fp32 [CI] | rollout ΔF1 |
|---|---|---|---|---|---|---|---|
| original v2 fp32 | 0.375 | 0.752 | 0.808 | 0.588 | 0.886 | | |
| PTQ pc_max_cs | 0.375 | 0.735 | 0.789 | 0.574 | 0.861 | -0.018 [-0.021, -0.015] | -0.025 [-0.028, -0.021] |
| QAT float | 0.35 | 0.758 | 0.816 | 0.596 | 0.887 | | |
| **QAT + pc_max_cs int8** | 0.375 | **0.741** | 0.797 | 0.581 | 0.866 | **-0.012 [-0.017, -0.007]** | -0.021 [-0.027, -0.016] |

QAT recovers ~0.006 F1 overall (half of it on flight frames). Against its own float model, the int8 gap stays
-0.018 [-0.021, -0.015]. The gain comes from the fine-tuned weights tolerating int8, not from closing the precision
shift. That shift (int8 lifts heatmap peaks above threshold: precision -0.035 to -0.045) persists. Next options:
longer QAT, or a heatmap-head bias/threshold calibration on val for the int8 model. **Recommended detector to deploy:
QAT + pc_max_cs** (integer-only, 0 LSB-checkable through the same IR path).
