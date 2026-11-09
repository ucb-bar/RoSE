#!/usr/bin/env python3
"""Stage 5: FusedSensorNet rate sweep on the contended stack, FIVE arms, with
gate-flight success measured per cell rather than interpolated.

What changed from stage 4
-------------------------
Stage 4's uROS arms were whole-model-PINNED XPU-RT schedules, because
harness_microros could not build a multi-input model at all. They carried no
rclc executor/session/timer cost, so they were a LOWER BOUND on fixed pinning.
net_input_binders.h fixed that, so the real rclc arms are measured here and the
pinned cells are retained as the bound they always were -- a real arm must cost
at least its bound, and that is now a checkable claim instead of a caveat.

Stage 4 also read flight success off the stage-2 curve, which swept nav RATE
only, at zero added latency. That is fine for XPU-RT and uROS-B (both finish an
inference in 5-18 ms = under one 20 ms control step) and wrong for uROS-A,
whose inference takes ~291 ms. So each cell is now flown at its own measured
(rate, latency) point.

Arms, all on F2 'hetero' (1 Gemmini-Q0.31 hart + 1 Saturn-RVV hart):
  cwb    XPU-RT cpsat:warmbest, per-op across both harts
  urosA  real rclc: yolo@hart2 rvv_f16, fused+mlp@hart0 gemmini_q31
  urosB  real rclc: yolo@hart0 gemmini_q31, fused+mlp@hart2 rvv_f16
  pinA   whole-model pinned schedule, same placement as urosA   (lower bound)
  pinB   whole-model pinned schedule, same placement as urosB   (lower bound)

Metrics
  yolo makespan     perception latency (metric A: aperiodic end - global start)
  delivered rate    fused instances over fused's OWN active window. Not over the
                    whole trace span: that includes trailing yolo/mlp work after
                    the last fused instance, which read a 4/4 cell as 28.5 Hz
                    for a 25 Hz request in the dronet sweep.
  exec latency      mean per-instance start->end. THIS, not lateness-vs-release,
                    is what the controller feels. rclc does not queue a backlog
                    for a late timer (it fires once when the executor next
                    spins), so a saturated net runs back-to-back and the age of
                    the freshest command is bounded by one execution, ~291 ms --
                    while lateness vs nominal release grows without bound
                    (419 -> 590 ms) and would overstate the staleness.
  worst lateness    kept separately, as the deadline-miss evidence it is.
  flight success    MEASURED: experiments/fused_gate_timing/out/n<N>_l<L>.json
                    at this cell's own (rate, latency), 6 episodes/point.
"""
from __future__ import annotations
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GT = "/scratch/dima/rose-infra/RoSE/experiments/fused_gate_timing"
US = 1 / 1000.0
CTRL_MS = 20.0        # sim.dt 0.01 * decimation 2 -> the eval's native 50 Hz
NATIVE_HZ = 1000.0 / CTRL_MS

APERIODIC = "yolov8_nano"
PTS = [(200, 2), (100, 4), (50, 8), (20, 20)]
ARMS = [("cwb",   "XPU-RT",          "xpurt"),
        ("urosA", "uROS yolo@rvv",   "uros"),
        ("urosB", "uROS fused@rvv",  "uros"),
        ("pinA",  "·pinA bound",     "xpurt"),
        ("pinB",  "·pinB bound",     "xpurt")]


# ---- flight: measured grid ------------------------------------------------
def flight_point(hz: float, lat_ms: float) -> tuple[int, int]:
    """The (nav_period_steps, nav_latency_steps) this cell must be flown at.

    The evaluator advances in whole 20 ms control steps, so a delivered rate is
    QUANTISED: a 19.8 Hz cell can only be flown at 25 Hz (n=2) or 16.7 Hz
    (n=3). Nearest is used, and flight_bracket() reports the two neighbours so
    a coarse cell is read as a range rather than a point."""
    n = max(1, int(round(NATIVE_HZ / hz))) if hz > 0 else 999
    l = max(0, int(round(lat_ms / CTRL_MS)))
    return n, l


def flight_bracket(hz: float, l: int):
    """(lo_pct, hi_pct) from the two integer step counts straddling this rate,
    or None when the rate lands on a step boundary (no quantisation error)."""
    if hz <= 0:
        return None
    import math
    x = NATIVE_HZ / hz
    lo_n, hi_n = math.floor(x), math.ceil(x)
    if lo_n == hi_n or lo_n < 1:
        return None
    a, b = flight_measured(hi_n, l), flight_measured(lo_n, l)   # hi_n = slower
    if a is None or b is None:
        return None
    return min(a[0], b[0]), max(a[0], b[0])


def flight_measured(n: int, l: int):
    """Prefer the point with the MOST episodes. At 6 episodes the standard
    error on a success rate is ~20 points, which is why some points were
    re-flown at 18 (out/n<N>_l<L>_e18.json) -- under a suffix so the published
    6-episode points stay byte-identical."""
    best = None
    import glob as _g
    for p in _g.glob(f"{GT}/out/n{n}_l{l}.json") + _g.glob(f"{GT}/out/n{n}_l{l}_e*.json"):
        d = json.load(open(p))["agg"]
        if best is None or d["episodes"] > best[1]:
            best = (100.0 * d["success_rate"], d["episodes"])
    return best


def flight_interp(hz: float) -> float:
    """Stage 4's rate-only interpolation, kept ONLY so the two can be compared
    -- it ignores latency, which is the whole uROS-A story."""
    g = sorted(json.load(open(f"{GT}/stage2_rate_sweep.json")),
               key=lambda r: r["nav_hz"])
    xs = [r["nav_hz"] for r in g]
    ys = [100.0 * r["success"] / r["episodes"] for r in g]
    if hz <= xs[0]:
        return ys[0]
    if hz >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if hz <= xs[i]:
            t = (hz - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


# ---- traces ---------------------------------------------------------------
def read_uartlog(tag: str):
    for root, _d, files in os.walk(os.path.join(HERE, "res", tag)):
        if "uartlog" in files:
            return open(os.path.join(root, "uartlog"), errors="ignore").read()
    return None


def _block(txt, begin, end):
    out, on = [], False
    for ln in txt.splitlines():
        ln = ln.rstrip().replace("\r", "")
        if begin in ln:
            on = True; continue
        if end in ln:
            on = False; continue
        if on and ln and not ln.startswith("entry_id"):
            out.append(ln.split(","))
    return out


def parse(txt, kind):
    """The two harnesses emit different blocks with different column counts."""
    rows = []
    if kind == "xpurt":
        # Column map (15 fields; the 14-field form predates `ticks_per_sec`,
        # which is APPENDED, so 12/13 hold actual_start/end either way):
        #   0 entry_id 1 network 2 instance 3 dispatch_id 4 op 5 name
        #   6 core_kind 7 hart 8 predicted_start_ms 9 predicted_duration_ms
        #   10 worker_kind_idx 11 worker_hart 12 actual_start_cycles
        #   13 actual_end_cycles 14 ticks_per_sec
        # The same block also carries 12-field SUMMARY lines whose columns mean
        # something else; `< 14` drops them.
        for f in _block(txt, "XPURT_TRACE_BEGIN", "XPURT_TRACE_END"):
            if len(f) < 14:
                continue
            try:
                did = int(f[3])
                # dispatch_id < 0 = kernel-less ALIAS ops (worker_hart -1) that
                # emit no call and carry actual_start = actual_end = 0. Keeping
                # them pulls the metric-A origin from 24 us to 0 and inflates
                # every XPU-RT makespan by that much. Measured on
                # fusedrate_20ms_cwb: 8 such rows, all `chunk2_c1`.
                if did < 0:
                    continue
                rows.append(dict(net=f[1], inst=f[2], did=did, kind=f[6],
                                 hart=f[7], pred=float(f[9]),
                                 t0=int(f[12]), t1=int(f[13])))
            except ValueError:
                continue
    else:
        for f in _block(txt, "MODELBLASTER_ROS_TRACE_BEGIN",
                        "MODELBLASTER_ROS_TRACE_END"):
            if len(f) < 10:
                continue
            try:
                rows.append(dict(net=f[1], inst=f[2], did=int(f[3]), kind=f[6],
                                 hart=f[7], pred=0.0,
                                 t0=int(f[8]), t1=int(f[9])))
            except ValueError:
                continue
    return rows


def summarise(tag, kind, period, target):
    txt = read_uartlog(tag)
    if txt is None:
        return None
    R = parse(txt, kind)
    ap = [r for r in R if r["net"] == APERIODIC]
    if not R or not ap:
        return None
    o = min(r["t0"] for r in R)
    yolo_ms = (max(r["t1"] for r in ap) - o) * US

    fu = [r for r in R if r["net"].startswith("fused")]
    inst = collections.defaultdict(list)
    for r in fu:
        inst[r["inst"]].append(r)

    # Release base: the run origin for XPU-RT (its schedule is absolute), the
    # net's own first start for uROS (its rclc timer is armed after session
    # bring-up, which is not at t=0 and differs per placement).
    base = o if kind == "xpurt" else (min(r["t0"] for r in fu) if fu else o)
    late, execs, miss = [], [], 0
    for k, es in sorted(inst.items(), key=lambda kv: kv[0]):
        try:
            i = int(k)
        except ValueError:
            continue
        s = min(e["t0"] for e in es); e_ = max(e["t1"] for e in es)
        execs.append((e_ - s) * US)
        lt = (e_ - base) * US - i * period
        late.append(lt)
        if lt > period:
            miss += 1

    if fu and len(inst) > 1:
        win = (max(r["t1"] for r in fu) - min(r["t0"] for r in fu)) * US
        # n instances span n-1 periods, not n
        dhz = (len(inst) - 1) / win * 1000.0 if win > 0 else 0.0
    else:
        win, dhz = 0.0, 0.0

    # mlp_control is the 100 Hz flight-control loop and it is a CONSTRAINT of
    # this workload, not scenery. Reporting only fused's delivered rate hid
    # that arm A starves the controller too: it shares the Gemmini hart with a
    # 297 ms fused inference, so its 40 instances stretch over 2.4 s.
    mlp = [r for r in R if r["net"] == "mlp_control"]
    if mlp:
        mi = len({r["inst"] for r in mlp})
        mw = (max(r["t1"] for r in mlp) - min(r["t0"] for r in mlp)) * US
        mlp_hz = (mi - 1) / mw * 1000.0 if mi > 1 and mw > 0 else 0.0
    else:
        mi, mlp_hz = 0, 0.0

    exec_mean = sum(execs) / len(execs) if execs else 0.0
    n, l = flight_point(dhz, exec_mean)
    fm = flight_measured(n, l)
    per = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in R:
        a = per[r["net"]]; a[0] += 1
        a[1] += (r["t1"] - r["t0"]) * US; a[2] += r["pred"]

    return dict(tag=tag, kind=kind, period=period, target=target, rows=len(R),
                yolo_ms=yolo_ms,
                span=(max(r["t1"] for r in R) - o) * US,
                fused_inst=len(inst), delivered_hz=dhz, fused_window=win,
                exec_mean_ms=exec_mean,
                exec_max_ms=max(execs) if execs else None,
                worst_late_ms=max(late) if late else None,
                fused_miss=miss,
                mlp_inst=mi, mlp_hz=mlp_hz,
                flight_n=n, flight_l=l,
                flight=fm[0] if fm else None,
                flight_eps=fm[1] if fm else None,
                flight_bracket=flight_bracket(dhz, l),
                flight_interp=flight_interp(dhz),
                per_net={k: tuple(v) for k, v in per.items()})


def main():
    emit = "--emit-flight-points" in sys.argv
    out, need = {}, []
    print("=" * 126)
    print("STAGE 5 - FusedSensorNet rate sweep, REAL micro-ROS arms "
          "(yolo one-shot + fused @ P + mlp_control @ 100 Hz, 400 ms horizon)")
    print("F2 'hetero'; flight success MEASURED per cell at its own "
          "(delivered rate, mean exec latency); · rows are the stage-4 bounds")
    print("=" * 126)
    h = (f"{'req':>6s} {'arm':>16s} {'yolo ms':>8s} {'inst':>7s} "
         f"{'deliv':>8s} {'exec ms':>8s} {'worst late':>11s} {'miss':>6s} "
         f"{'mlp n@Hz':>12s} {'fly pt':>8s} {'flight':>8s} {'quant':>9s}")
    print(h); print("-" * len(h))
    for P, N in PTS:
        for suf, lbl, kind in ARMS:
            tag = f"fusedrate_{P}ms_{suf}"
            s = summarise(tag, kind, float(P), N)
            if not s:
                print(f"{1000/P:5.0f}Hz {lbl:>16s}   (no trace)")
                continue
            out[tag] = s
            if s["flight"] is None:
                need.append((s["flight_n"], s["flight_l"]))
            fl = f"{s['flight']:6.0f}%" if s["flight"] is not None else "  NEED"
            br = s.get("flight_bracket")
            bs = f"[{br[0]:.0f}-{br[1]:.0f}]" if br else ""
            wl = f"{s['worst_late_ms']:.1f}" if s["worst_late_ms"] is not None else "-"
            print(f"{1000/P:5.0f}Hz {lbl:>16s} {s['yolo_ms']:8.2f} "
                  f"{s['fused_inst']:3d}/{N:<3d} {s['delivered_hz']:6.1f}Hz "
                  f"{s['exec_mean_ms']:8.1f} {wl:>11s} "
                  f"{s['fused_miss']:3d}/{s['fused_inst']:<2d} "
                  f"{s['mlp_inst']:3d}@{s['mlp_hz']:6.1f}Hz "
                  f"n{s['flight_n']}_l{s['flight_l']:<4d} {fl:>8s}{bs:>9s}")
        print()
    json.dump(out, open(f"{HERE}/measured.json", "w"), indent=1)
    print(f"wrote {HERE}/measured.json ({len(out)} cells)")
    if need:
        uniq = sorted(set(need))
        pts = " ".join(f"{n}:{l}" for n, l in uniq)
        print(f"\n{len(uniq)} flight point(s) NOT yet measured: {pts}")
        if emit:
            open(f"{HERE}/flight_points.txt", "w").write(pts + "\n")
            print(f"wrote {HERE}/flight_points.txt")
        print(f"  POINTS=\"{pts}\" bash {GT}/run_sweep.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
