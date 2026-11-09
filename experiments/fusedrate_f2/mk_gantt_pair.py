#!/usr/bin/env python3
"""XPU-RT per-op vs real micro-ROS fused@rvv — same workload, same machine, one
shared time axis.

WHY THIS FIGURE: the two arms deliver the SAME nav rate (49.6 vs 49.3 Hz) and
the SAME flight success (100%), so a table of those two columns says "equal".
They are not equal. uROS-B buys that rate by giving yolov8_nano the Gemmini
hart, where its silu_s8 has no vector unit and runs as a scalar loop. The cost
shows up in a third column, and on a shared axis it is the whole picture.

Cell: fusedrate_20ms_* = a 20 ms fused period = the 50 Hz request, 20 declared
fused instances over the 400 ms horizon, mlp_control at 10 ms x 40.

Both panels are FPGA traces, mtime ticks at 1 MHz (one tick = one microsecond),
plotted on the SAME x limit so the comparison is visual rather than arithmetic.
The record formats differ and mixing them is a real trap, so the parser is
imported from analyse.py rather than re-written here -- that also guarantees the
figure and measured.json cannot drift apart.
"""
from __future__ import annotations
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyse import parse, read_uartlog, US          # noqa: E402

CELL = os.environ.get("CELL", "20ms")
ARMS = [("cwb",   "xpurt", "XPU-RT — per-operation schedule (cpsat:warmbest)"),
        ("urosB", "uros",  "micro-ROS — whole model pinned (fused+mlp@rvv, yolo@gemmini)")]
NET_COLOR = {"yolov8_nano": "#1971C2", "fused_full": "#E8590C",
             "mlp_control": "#2F9E44"}
APERIODIC = "yolov8_nano"


def load(suf, kind):
    txt = read_uartlog(f"fusedrate_{CELL}_{suf}")
    if txt is None:
        sys.exit(f"no uartlog for fusedrate_{CELL}_{suf}")
    rows = parse(txt, kind)
    o = min(r["t0"] for r in rows)
    return [dict(net=r["net"], hart=int(r["hart"]),
                 s=(r["t0"] - o) * US, e=(r["t1"] - o) * US) for r in rows]


def busy_union(rows, hart, lo=0.0, hi=None):
    """Union of intervals on a hart within [lo, hi), never the sum -- per-op
    rows on one hart can overlap (a dispatch that spawns pool work reports the
    outer span).

    The window matters. Over the FULL span both arms spend most of their time
    in the same periodic-only tail after yolo finishes, so whole-span
    utilisation reads ~18-22% for XPU-RT and makes it look idle when in fact it
    finished the aperiodic work 5x sooner. Utilisation during the yolo window
    is what a makespan comparison is actually about."""
    iv = sorted((max(r["s"], lo), min(r["e"], hi) if hi is not None else r["e"])
                for r in rows if r["hart"] == hart
                and (hi is None or r["s"] < hi) and r["e"] > lo)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if ce is None or s > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        tot += ce - cs
    return tot


data = {suf: load(suf, kind) for suf, kind, _ in ARMS}
# One shared limit, set by the SLOWER arm. Normalising each panel to its own
# span is what would make these two look alike.
xmax = max(max(r["e"] for r in rows) for rows in data.values()) * 1.015

fig, axes = plt.subplots(2, 1, figsize=(14.2, 6.6), sharex=True)
seen = {}
for ax, (suf, _kind, title) in zip(axes, ARMS):
    rows = data[suf]
    ap = [r for r in rows if r["net"] == APERIODIC]
    yolo_done = max(r["e"] for r in ap)
    fu = [r for r in rows if r["net"].startswith("fused")]
    harts = sorted({r["hart"] for r in rows})
    span = max(r["e"] for r in rows)
    # ONE SUB-LANE PER NETWORK WITHIN EACH HART.
    #
    # Drawing every net at the same y hides preemption: on hart 2 of the uROS
    # arm, mlp_control and fused_full are two rclc executor threads sharing one
    # hart, and mlp preempts fused mid-inference -- 20 of mlp's 40 instances
    # fall ENTIRELY INSIDE a fused instance's span. Painted at the same y they
    # are covered by the orange block, so the row reads as 1 mlp per 1 fused
    # when the truth is 2 per 1 (mlp 9.745 ms, fused 19.997 ms). Sub-lanes make
    # the overlap visible instead of silently dropping half the bars.
    lanes = {}
    for h in harts:
        nets_h = sorted({r["net"] for r in rows if r["hart"] == h},
                        key=lambda n: list(NET_COLOR).index(n)
                        if n in NET_COLOR else 99)
        for k, n in enumerate(nets_h):
            lanes[(h, n)] = (k, len(nets_h))
    for r in rows:
        c = NET_COLOR.get(r["net"], "#868E96")
        k, nl = lanes[(r["hart"], r["net"])]
        full = 0.74
        hgt = full / nl
        y = harts.index(r["hart"]) - full / 2 + hgt * (k + 0.5)
        ax.barh(y, max(r["e"] - r["s"], 0.05), left=r["s"],
                height=hgt * 0.86, color=c, edgecolor="none", zorder=3)
        seen[r["net"]] = c
    ax.axvline(yolo_done, color="#1971C2", ls="--", lw=1.5, zorder=4)
    ax.annotate(f"yolo done\n{yolo_done:.1f} ms", (yolo_done, -0.52),
                color="#1971C2", fontsize=9.5, ha="left" if yolo_done < xmax*0.7 else "right",
                va="bottom", xytext=(5 if yolo_done < xmax*0.7 else -5, 0),
                textcoords="offset points", fontweight="bold")
    ax.set_yticks(range(len(harts)))
    ax.set_yticklabels(
        [f"hart {h}\n{100*busy_union(rows, h, 0.0, yolo_done)/yolo_done:.0f}% busy"
         f"\nin yolo window" for h in harts], fontsize=8.4)
    n_inst = len({(r["net"], round(r["s"], 3)) for r in fu}) and len(fu) // 16
    ax.set_title(f"{title}\nyolov8_nano done at {yolo_done:.2f} ms   ·   "
                 f"{len(fu)} fused dispatches = {n_inst} instances",
                 fontsize=10.8, loc="left")
    ax.grid(axis="x", alpha=0.25, zorder=0); ax.set_axisbelow(True)
    ax.invert_yaxis()
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

axes[1].set_xlabel("target time (ms)   —   SHARED axis, 1 MHz mtime ticks")
axes[0].set_xlim(0, xmax)

a = max(r["e"] for r in data["cwb"] if r["net"] == APERIODIC)
b = max(r["e"] for r in data["urosB"] if r["net"] == APERIODIC)
fig.suptitle(
    "Same nav rate, same flight success, 5.2x the perception latency\n"
    "FusedSensorNet @20 ms x20 + mlp_control @10 ms x40 + yolov8_nano one-shot, "
    f"on hetero (1 Gemmini + 1 Saturn-RVV hart) — XPU-RT finishes yolo {b/a:.2f}x sooner",
    fontsize=12.5, x=0.008, ha="left")
fig.legend(handles=[Patch(color=c, label=n) for n, c in
                    sorted(seen.items(), key=lambda kv: -len(kv[0]))],
           loc="lower center", ncol=3, frameon=False, fontsize=9.5,
           bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=[0, 0.05, 1, 0.9])
for ext in ("png", "pdf"):
    fig.savefig(f"{HERE}/gantt_xpurt_vs_urosB_{CELL}.{ext}", dpi=170, bbox_inches="tight")
print(f"wrote:\n  {HERE}/gantt_xpurt_vs_urosB_{CELL}.png"
      f"\n  {HERE}/gantt_xpurt_vs_urosB_{CELL}.pdf")
for suf, _k, t in ARMS:
    rows = data[suf]
    ap = max(r["e"] for r in rows if r["net"] == APERIODIC)
    print(f"  {suf:6s} yolo done {ap:8.2f} ms   span {max(r['e'] for r in rows):8.2f} ms"
          f"   dispatches {len(rows)}")
