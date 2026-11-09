# Stage 4 — the full sweep: FusedSensorNet rate on the contended stack

The dronet-rate sweep's structure, now with the real nav net and with
**4-gate flight success** as the outcome metric instead of makespan.
Stages 1–3 are in `experiments/fused_f2/` and `experiments/fused_gate_timing/`.

## 1. Setup

`hetero` = 1 Gemmini-Q0.31 hart + 1 Saturn-RVV hart on
`f2_quad_hetero_norose_tacit_q31_60mhz`. **Three networks, two harts**, which
is what forces the choice:

- `yolov8_nano` one-shot — heavy perception
- `fused_full` (FusedSensorNet) — rate swept 5 / 10 / 20 / 50 Hz over a 400 ms horizon
- `mlp_control` — fixed 100 Hz

Three arms, **all 12 cells executed on FireSim F2 under the same validated
runtime**, all passing identity / entries / fault / trace gates (12/12):

| arm | placement |
|---|---|
| `cwb` | XPU-RT `cpsat:warmbest`, per-op across both harts |
| `pinA` | whole-model pinned: yolo@rvv, fused+mlp@gemmini |
| `pinB` | whole-model pinned: fused+mlp@rvv, yolo@gemmini |

> **Superseded: §2–4 are the stage-4 record only.** Their pinned arms are proxies and their
> flight column is the old zero-latency interpolation. The current results are §5.5–5.6 (real
> micro-ROS arms, flight flown per cell); `fusedrate_sweep.png` plots those.

## 2. Measured

| requested | arm | yolo makespan | fused delivered | flight success |
|---|---|---|---|---|
| 5 Hz | **XPU-RT** | **61.22 ms** | 4.9 Hz (2/2) | 49% |
| 5 Hz | pinA | 166.06 ms | **1.6 Hz** (2/2, worst resp 419.7 ms) | **17%** |
| 5 Hz | pinB | 318.51 ms | 4.9 Hz (2/2) | 49% |
| 10 Hz | **XPU-RT** | **61.09 ms** | 9.9 Hz (4/4) | 83% |
| 10 Hz | pinA | 166.00 ms | **1.6 Hz** (**2/4**, worst 514.4 ms) | **17%** |
| 10 Hz | pinB | 320.06 ms | 9.8 Hz (4/4) | 82% |
| 20 Hz | **XPU-RT** | **61.30 ms** | 19.8 Hz (8/8) | 94% |
| 20 Hz | pinA | 166.00 ms | **1.6 Hz** (**2/8**, worst 561.8 ms) | **17%** |
| 20 Hz | pinB | 320.25 ms | 19.7 Hz (8/8) | 94% |
| 50 Hz | **XPU-RT** | **61.38 ms** | **49.6 Hz (20/20)** | **100%** |
| 50 Hz | pinA | 166.03 ms | **1.6 Hz** (**2/20**, worst 590.2 ms) | **17%** |
| 50 Hz | pinB | 320.95 ms | 49.3 Hz (20/20) | 100% |

![stage 4](fusedrate_sweep.png)

## 3. What it shows

**pinA is saturated at every requested rate.** It delivers exactly **2**
FusedSensorNet instances whether 2, 4, 8 or 20 are asked for — 1.6 Hz
delivered, 17% flight success, flat. Asking for more nav rate does not merely
fail to help, it produces nothing: worst-case response grows 419 → 590 ms
while delivery stays at 2. That is the whole-model pinning ceiling
(fused costs 291.07 ms measured on the Gemmini hart, and here it also shares
that hart with `mlp_control`, which is why delivery lands at 1.6 Hz rather
than the 3.4 Hz fused-alone implies).

**pinB keeps the nav rate but pays 5.2x on perception.** It tracks the
requested rate as well as XPU-RT does and reaches the same 100% flight at
50 Hz — at a yolo makespan of **318–321 ms against XPU-RT's 61 ms**, flat
across the sweep.

**XPU-RT is the only arm that gets both**, at every rate: yolo pinned near
61 ms *and* FusedSensorNet delivered at 99% of request, up to 100% flight
success. The per-op schedule holds fused's worst-case response at 9.1–18.1 ms
against periods of 200–20 ms.

So the choice whole-model pinning faces is not a tuning question — it is
**which of the two requirements to fail**. Panels B and C of the figure are
the same experiment: picking a point on B costs you a point on C, unless the
scheduler places per op.

## 4. The honest caveats

- **The pinned arms are not the rclc harness.** They are true whole-model
  pinned schedules (`pin_schedule.py`) executed under `harness_xpurt`: one
  network, one hart, one backend, instances serialized, missed periods dropped
  rather than queued — the rclc behaviour the dronet sweep measured. They do
  **not** carry rclc executor overhead, which is why they were described here
  as a *lower bound* on uROS cost. **§5.5 shows that was wrong** — measured, the
  real rclc arm is 0.3–0.8% *faster* on yolo makespan, because the pinned arm
  pays XPU-RT's own per-dispatch overhead instead. Read them as a proxy accurate
  to <1%, not as a bound in either direction.
- **Flight success is interpolated, not re-flown per cell.** It is the
  stage-2 curve (measured, 6 episodes per point, clean 4-gate course)
  evaluated at each cell's *measured delivered rate*. The flight itself was
  measured; the mapping from delivered rate to success is.
- `pin_schedule.py` was validated against hardware before use: pinning
  fused_full alone to the Gemmini hart predicts 300.97 ms, the solver's own
  forced placement predicts 300.98, and hardware measured 291.07 (+3.4%).

## 5. Stage 5 — the real micro-ROS arms (supersedes the pinned bounds)

Caveat 1 above is now closed. `harness_microros` builds multi-input models, so
the uROS rows can be the real rclc harness instead of a lower bound.

### 5.1 The blocker and the fix

`main.c` bound each network's state struct in two places — `s_a/s_b/s_c` on the
legacy ≤3-net path and `MB_NET_INIT` on the net-table path — and both hardcoded
a single `.input`. A multi-input state struct has no such member, so any build
containing FusedSensorNet died at compile time:

```
error: 'model_fused_full_state_t' has no member named 'input'
error: 'model_fused_full_test_input' undeclared
        (did you mean 'model_fused_full_test_input2'?)
```

Arity **cannot be keyed off the model name**: `fused_full` has one input at fp16
and three at int8. So it is read from the staged `model.h` of the build actually
being compiled, by the same function the XPU-RT generator already used
(`generate_xpurt_main._model_input_members`). A new
`pipeline/emit_microros_binders.py` turns that into preprocessor macros, which
`harness_microros/CMakeLists.txt` generates into `net_input_binders.h`:

```c
#define MB_BIND_TEST_INPUTS_FUSED_FULL(s) do { \
	(s).input0 = model_fused_full_test_input0; \
	(s).input1 = model_fused_full_test_input1; \
	(s).input2 = model_fused_full_test_input2; \
} while (0)
```

The old `TEST_INPUT(name)` macro was **removed**, not left dead: it compiles for
every single-input model and fails only on a multi-input one, which is exactly
the trap being closed.

### 5.2 Two things worth verifying, and how

- **Inert for every published cell.** Rebuilt `dronetrate_40ms_urosA` with the
  patched harness: the **stripped ELF and the symbol table are bit-identical**
  (`61cd7bdffa0d64cd19bca75c7b7992df`, `6340d8427c259dfc7e3a061abc926b93`).
  The 2.69 MB of differing bytes are all debug-info line numbers, which the
  patch shifted. No single-input result moves.
- **Bound in the right order.** The uROS harness does **no** golden check, so a
  swapped input would produce plausible numbers and no error. The binder emits
  byte-identical assignments to what `generate_xpurt_main` emits for the same
  model — and that generator produced the ELF whose `fused_full` output was
  validated numerically against hardware in stage 1. The uROS arms inherit that
  validation rather than asserting correctness by construction.

Per-ELF build gates, beyond the two the dronet sweep already used: the three
`model_fused_full_test_input[0-2]` symbols must be present (a silent fallback to
a single-input model would still emit `run_graph_a/b/c`), and cmake must echo
back `instances=1;<N>;40` (`INSTANCES` is opt-in — a typo would fall back to the
global `NET_A_MAX_ITERS` cap and change what the cell measures). The linker also
keeps only the pinned backend's dispatch table per model, which confirms the
placement structurally: `FUSED_FULL_…_GEMMINI_Q31` + `YOLOV8_NANO_…_RVV_F16` for
arm A, exactly inverted for B.

### 5.3 Two workload corrections, without which the arms are not comparable

Both read out of the XPU-RT schedules rather than re-chosen, so every arm is
asked for exactly the same thing (`yolo` 1 one-shot, `fused` N at period P,
`mlp_control` 40 at 10 ms = a 400 ms horizon):

- **`mlp_control` runs at 10 ms / 40 instances**, i.e. 100 Hz — not the 20 ms the
  dronet sweep used.
- **`MICROROS_INSTANCE_WINDOW=1` is required here and was not in the dronet
  sweep.** The legacy rule closes the run window when the *first* network
  finishes (the one-shot yolo), and rclc timers first fire at `t_init+period`,
  so a periodic net whose period exceeds that window fires **zero** times. In
  the dronet sweep dronet's 5–40 ms period was always far inside the 166–320 ms
  window. Here fused's period reaches 200 ms against arm A's ~166 ms yolo
  makespan — exactly that trap. `=1` closes the window only when every net meets
  its own declared target, which is what the XPU-RT arms ran. Metric A is
  unaffected: yolo's makespan is measured over yolo's own rows.

Expected and not a defect: **arm A runs long.** rclc does not queue a backlog for
a late timer — it fires once when the executor next spins — so fused on the
Gemmini hart runs back-to-back at ~291 ms and needs ~5.8 s of guest time to
deliver the 20 instances XPU-RT delivers inside 400 ms. `run_uros.sh` therefore
sizes the fq timeout per placement (7200 s for A, 2400 s for B) rather than
shrinking the target.

### 5.4 Flight: measured per cell, on both axes

Stage 4's flight column came from the stage-2 *rate* curve at zero latency.
`experiments/fused_gate_timing/README.md` §1b has the new two-axis sweep; the
consequence here is that **pinA's 17% was understated — re-flown at its own
point (1.6 Hz with 305 ms exec latency) it is 0%, 6/6 crashes.** `analyse.py`
now flies each cell at its own `(delivered rate, mean exec latency)`, reports the
quantisation bracket when the rate does not land on a whole control step, and
keeps the old interpolated value side by side so the two can be compared.

Latency is taken as **mean per-instance execution time**, not lateness against
the nominal release. For a saturated net the lateness grows without bound
(419 → 590 ms) while the age of the freshest available command stays bounded by
one execution — so lateness would overstate staleness. Lateness is still
reported, as the deadline-miss evidence it is.

### 5.5 Measured — all 20 cells on F2, flight flown per cell

8/8 real-rclc cells passed every gate, including the two new ones: the boot
banner's hart matched and fused's own reported iteration count equalled the
declared target in all eight.

| requested | XPU-RT (yolo / delivered / flight) | uROS yolo@rvv | uROS fused@rvv |
|---|---|---|---|
| 5 Hz | **61.22 ms** / 4.9 Hz / 67% | 165.37 / **1.7 Hz** / **0%** | 317.54 / 4.8 Hz / 67% |
| 10 Hz | **61.09 ms** / 9.9 Hz / 83% | 165.42 / **2.5 Hz** / 33% | 317.69 / 9.8 Hz / 83% |
| 20 Hz | **61.30 ms** / 19.8 Hz / 83% | 165.44 / **2.9 Hz** / 33% | 317.87 / 19.7 Hz / 83% |
| 50 Hz | **61.38 ms** / **49.6 Hz** / **100%** | 165.41 / **3.1 Hz** / 67% | 318.38 / 49.3 Hz / 100% |

![stage 5](fusedrate_sweep.png)

**The stage-4 conclusion survives contact with the real harness.** XPU-RT is
still the only arm that gets both: 61 ms perception *and* the requested nav rate
*and* 100% flight at 50 Hz. `uROS fused@rvv` matches XPU-RT's delivered rate and
flight exactly, at **317–318 ms of perception against 61 ms — 5.2×**, flat
across the sweep. `uROS yolo@rvv` keeps perception at 165 ms and never gets the
nav rate: it saturates at 3.1 Hz and **misses every single deadline**
(2/2, 4/4, 8/8, 20/20).

### 5.5b "fused@rvv performs the same as XPU-RT" — only on two of three axes

![gantt](gantt_xpurt_vs_urosB_20ms.png)

Both arms deliver ~49.5 Hz and 100% flight, so on those two columns they are
equal. The Gantt (50 Hz cell, shared time axis) shows what the third column
costs, and *why*:

| | XPU-RT | uROS fused@rvv |
|---|---|---|
| yolo done | **61.36 ms** | 318.38 ms (**5.19x**) |
| hart 0 busy, yolo window | 78% | 100% (yolo alone) |
| hart 2 busy, yolo window | 62% | **29%** |

XPU-RT splits yolov8_nano **per operation across both harts** — the blue bars
appear on hart 0 and hart 2 — and interleaves fused and mlp around it. uROS
pins the whole model to hart 0, where it runs as one unbroken 318 ms block
while **hart 2 sits 71% idle**. Same silicon, same workload; one arm uses half
of it.

The reason yolo is slow on hart 0 at all is that harts 0/1 are Rocket+Gemmini
with **no vector unit**, so yolo's `silu_s8` (57 of its 147 dispatches,
233 of its 319 ms) runs as a scalar loop. Whole-model pinning has to put yolo
somewhere, and both options are bad: on the Gemmini hart it costs 5.2x, on the
RVV hart it takes the hart FusedSensorNet needs (that is arm A, which then
saturates nav at 3.1 Hz). Per-op scheduling is what escapes the dilemma.

Regenerate at another rate with `CELL=200ms python3 mk_gantt_pair.py`.

### 5.5c mlp_control: declared 100 Hz, and arm A starves it too

`mlp_control` is the flight-control loop and a **constraint** of this workload,
not scenery. It is declared at 9.98–10 ms = **100 Hz, the same as the canonical
3-net example** — it was never lowered here. Delivered:

| requested fused rate | XPU-RT | uROS fused@rvv | uROS yolo@rvv |
|---|---|---|---|
| 5 Hz | 40 @ **100.1 Hz** | 40 @ 99.9 Hz | 40 @ **43.8 Hz** |
| 10 Hz | 40 @ **100.1 Hz** | 40 @ 100.1 Hz | 40 @ **27.6 Hz** |
| 20 Hz | 40 @ **100.1 Hz** | 40 @ 99.9 Hz | 40 @ **17.9 Hz** |
| 50 Hz | 40 @ **100.1 Hz** | 40 @ 100.0 Hz | 40 @ **16.5 Hz** |

**This was missing from the earlier write-up, and it strengthens the arm-A
result.** I reported fused's delivered rate and deadline misses but never
checked the controller's. Arm A does not merely starve the nav net to 3.1 Hz —
it starves the **100 Hz flight controller to 16.5 Hz**, a 6x shortfall, because
mlp shares the Gemmini hart with a 297 ms fused inference. Arm A fails *both*
real-time requirements, not one.

Two reading traps worth naming:

- **Half the mlp bars were invisible in the first version of the Gantt, and
  that was a plotting bug, not a rate.** mlp_control and fused_full are two
  rclc executor threads sharing one hart, and **mlp preempts fused
  mid-inference**: measured, **20 of mlp's 40 instances fall entirely inside a
  fused instance's span** (21 of 40 on the XPU-RT arm). Drawn at the same y,
  those 20 were painted under the orange block, so hart 2 read as one mlp per
  one fused when the truth is two per one — mlp every **9.745 ms**, fused every
  **19.997 ms**. Fixed by giving every network its own sub-lane within a hart,
  which makes the preemption visible rather than silently dropping bars. Note
  the consequence for the numbers: fused's 5.5 ms measured execution *includes*
  being preempted by mlp twice.
- **Per-hart appearance is still not the delivered rate.** XPU-RT additionally
  spreads mlp's 40 instances across *both* harts (20 on hart 0, 22 touching
  hart 2), so each row carries about half of them; uROS-B puts all 40 on hart
  2. Both deliver 100 Hz globally.
- **The pinned rows' mlp numbers are garbage, by construction.** `pinA` reads
  `2 @ 949.7 Hz` at the 50 Hz request: `pin_schedule.py` *drops* the instances
  that do not fit, so 2 of 40 survive and the survivors are packed into a short
  window. That is the same falsified drop model as §5.6(b). The instance count
  is printed next to the rate precisely so this cannot be misread as the
  controller running fast.

For the record, the one place the controller period genuinely differed: the
**dronet-rate sweep used 20 ms = 50 Hz**, half the canonical rate. That was a
choice local to that experiment, not a property of the platform.

### 5.6 Where the proxy was wrong — two corrections worth recording

**(a) It was not a lower bound.** The pinned arms were described as a lower
bound on uROS cost because they carry no rclc overhead. Measured, the real arm
is *faster*:

| | real uROS-B yolo | pinB | Δ | real uROS-A yolo | pinA | Δ |
|---|---|---|---|---|---|---|
| 5 Hz | 317.54 | 318.51 | −0.31% | 165.37 | 166.06 | −0.42% |
| 50 Hz | 318.38 | 320.95 | −0.80% | 165.41 | 166.03 | −0.37% |

The reasoning counted only one runtime's overhead. The pinned arm runs under
`harness_xpurt`, which pays its own per-dispatch cost (schedule walk, 14-column
trace rows) that rclc does not. The two scale with different things, which is
why the sign flips *between models in the same cell*: on yolo (155 dispatches,
1 instance) XPU-RT is 2.4 ms slower ≈ 15 µs/dispatch; on fused (16 dispatches,
N instances) rclc is ~0.3 ms slower *per instance*. Consistent across all four
cells, but not separately instrumented — treat as the likely mechanism.

**(b) It got the FAILURE MODE wrong, not just the magnitude.** This is the one
that matters. `pin_schedule.py` modelled rclc as **dropping** a period it
cannot meet:

| requested | real uROS-A delivered | pinA predicted | real worst lateness | pinA predicted |
|---|---|---|---|---|
| 5 Hz | **2/2** | 2/2 | 402 ms | 420 ms |
| 10 Hz | **4/4** | 2/4 | 918 ms | 514 ms |
| 20 Hz | **8/8** | 2/8 | 2 099 ms | 562 ms |
| 50 Hz | **20/20** | 2/20 | **5 736 ms** | 590 ms |

**rclc does not lose a period.** It runs every released instance back-to-back
and falls further and further behind. So the real arm delivers everything asked
of it and is *late by 5.7 seconds* by the twentieth instance, where the model
predicted it would quietly drop 18 of them and stay within 590 ms.

That assumption came from the dronet-rate sweep — where dronet never saturated,
so it was never actually exercised. `pin_schedule.py` now carries this
measurement in its docstring: still usable as a makespan proxy (−0.4%) and a
saturation detector, **not** usable for delivered counts or miss magnitude.

**The flight consequence runs the other way.** Because the real arm reaches
3.1 Hz rather than a flat 1.6 Hz, it flies *better* than the proxy predicted —
67% at the 50 Hz request instead of 0%. Latency is taken as mean execution time
(~305 ms), not lateness: for a saturated back-to-back net the freshest available
command is at most one inference old, so the 5.7 s lateness is a scheduling
artifact rather than extra staleness. But note the direction of the two errors:
the proxy was *pessimistic* about flight and *optimistic* about deadline misses.

### 5.6b One correction to the XPU-RT parser (all stage-4/5 numbers, −0.02 ms)

`analyse.py` admitted trace rows with `dispatch_id < 0`. Those are kernel-less
**alias** ops (`chunk2_c1`, `worker_hart = -1`) that emit no call and carry
`actual_start = actual_end = 0`, so they pulled metric A's origin from 24 µs to
0 and inflated every XPU-RT makespan. 8 such rows per cell. Fixed; the effect is
−0.021 to −0.025 ms on all 12 XPU-RT cells (61.379 → 61.355 ms at 50 Hz) and
zero on the uROS cells, so no conclusion moves. Noted because the published
numbers shifted in the third decimal.

### 5.7 Reproducing

```
bash experiments/fusedrate_f2/build_uros_fusedrate.sh     # 8 ELFs, SERIAL, ~20 min
bash experiments/fusedrate_f2/run_uros.sh                 # ~31 min of F2 lane time
python3 experiments/fusedrate_f2/analyse.py --emit-flight-points
POINTS="$(cat experiments/fusedrate_f2/flight_points.txt)" \
  bash experiments/fused_gate_timing/run_sweep.sh         # any unflown cell points
python3 experiments/fusedrate_f2/analyse.py && python3 experiments/fusedrate_f2/mk_plot.py
```

Lane restore, if the instances are stopped — the `drain --off` is **not**
optional, a drained lane is never handed out even once the host is healthy, so
jobs sit `QUEUED` while the instance bills ([[rose-f2-lane-restore-drain]]):

```
ssh -i ~/.ssh/firesim.pem ubuntu@3.88.218.39 \
  "aws ec2 start-instances --region us-east-1 --instance-ids i-06fcff4a00db19fea \
   && sleep 150 && cd /home/ubuntu/fpga_queue && ./bin/fq drain --off f2-01"
```

### 5.8 Saturn/Rocket RTL bug scan (2026-11-09)

The F2 bitstream predates the fixes for three Saturn/Rocket bugs (VRF sub-byte mask writes,
`vsll/vsra/vssra.vi` immediates >= 16, MulDiv replay; `/scratch/dima/saturn_rootcause/REPORT.md`).
All 22 ELFs in `elf/` scan clean for all three with the corrected scanners (`scan_mask.py`
A=B=C=0, `scan_shift.py` e64_imm_ge16=0, `scan_elf.py` 0 followers), and the XPU-RT arms pass
their in-binary golden checks. The micro-ROS arms have no golden check. Static scan only: these
cells were not rerun on a fixed bitstream.

## 6. Files

- `pin_schedule.py` — whole-model pinning as a schedule generator
- `analyse.py`, `measured.json`, `mk_plot.py`, `fusedrate_sweep.png` / `.pdf`
- `mk_gantt_pair.py`, `gantt_xpurt_vs_urosB_20ms.png` / `.pdf` — XPU-RT vs the
  real rclc arm on one shared time axis (`CELL=` selects the rate)
- `run_all.sh` (stage 4), `run_uros.sh` (stage 5), `submit_fusedrate.sh`
- `build_uros_fusedrate.sh` — the real rclc arms
- `sched/`, `elf/`, `res/`, `logs/`
- harness change: `modelblaster/pipeline/emit_microros_binders.py`,
  `modelblaster/harness_microros/{CMakeLists.txt,src/main.c}`
- specs: `soc/sw/xpu-rt/data/toplevel/fusedrate/networks_fusedrate_<P>ms.json`
