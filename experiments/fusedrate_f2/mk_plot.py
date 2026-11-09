#!/usr/bin/env python3
"""Stage 5: the full sweep with the REAL micro-ROS arms. Three panels, because
the result is three-dimensional: delivered nav rate, flight success, and what
perception cost to get it.

The stage-4 pinned arms are drawn as thin dashed lines -- they are the LOWER
BOUND the real rclc arms must sit at or above, so showing both makes the bound
checkable on the figure instead of a sentence in the README."""
from __future__ import annotations
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(f"{HERE}/measured.json"))
PTS = [200, 100, 50, 20]
# (suffix, label, colour, marker, linestyle, linewidth, markersize)
ARMS = [("cwb",   "XPU-RT cpsat:warmbest (per-op)",      "#1f77b4", "o", "-",  2.0, 8),
        ("urosA", "uROS: yolo@rvv, fused@gemmini",       "#d62728", "s", "-",  2.0, 8),
        ("urosB", "uROS: fused@rvv, yolo@gemmini",       "#ff7f0e", "^", "-",  2.0, 8),
        ("pinA",  "·pinned-schedule bound (A)",          "#d62728", "s", ":",  1.1, 4),
        ("pinB",  "·pinned-schedule bound (B)",          "#ff7f0e", "^", ":",  1.1, 4)]


def series(suf, key):
    xs, ys = [], []
    for P in PTS:
        s = M.get(f"fusedrate_{P}ms_{suf}")
        if s and s.get(key) is not None:
            xs.append(1000.0 / P); ys.append(s[key])
    return xs, ys


def decade_axis(ax, ys=None):
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([5, 10, 20, 50]); ax.set_xticklabels(["5", "10", "20", "50"])
    if ys:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(ys); ax.set_yticklabels([str(v) for v in ys])


fig, axs = plt.subplots(1, 3, figsize=(16.6, 5.0))

ax = axs[0]
ax.plot([4, 60], [4, 60], ":", color="0.5", lw=1.3, label="requested = delivered")
for suf, lbl, c, mk, ls, lw, ms in ARMS:
    x, y = series(suf, "delivered_hz")
    ax.plot(x, y, ls, marker=mk, color=c, ms=ms, lw=lw, label=lbl)
decade_axis(ax, [2, 5, 10, 20, 50])
ax.set_xlabel("requested FusedSensorNet rate (Hz)")
ax.set_ylabel("DELIVERED rate (Hz)")
ax.set_title("A. What the drone actually gets")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7.2, loc="upper left")

ax = axs[1]
for suf, lbl, c, mk, ls, lw, ms in ARMS:
    x, y = series(suf, "flight")
    ax.plot(x, y, ls, marker=mk, color=c, ms=ms, lw=lw, label=lbl)
decade_axis(ax)
ax.set_xlabel("requested FusedSensorNet rate (Hz)")
ax.set_ylabel("4-gate flight success (%)")
ax.set_title("B. Does it fly?\n(flown per cell at its own rate AND exec latency)")
ax.grid(alpha=0.3); ax.set_ylim(-5, 112); ax.legend(fontsize=7.2, loc="center right")

ax = axs[2]
for suf, lbl, c, mk, ls, lw, ms in ARMS:
    x, y = series(suf, "yolo_ms")
    ax.plot(x, y, ls, marker=mk, color=c, ms=ms, lw=lw, label=lbl)
decade_axis(ax)
ax.set_xlabel("requested FusedSensorNet rate (Hz)")
ax.set_ylabel("yolov8_nano makespan (ms)")
ax.set_title("C. What perception paid for it")
ax.grid(alpha=0.3); ax.set_ylim(0, 400); ax.legend(fontsize=7.2, loc="center right")

fig.suptitle("Stage 5 — FusedSensorNet rate sweep on the contended stack "
             "(yolo + fused + mlp @100 Hz, 2 harts), real micro-ROS vs XPU-RT, "
             "measured on FireSim F2", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
for e in ("png", "pdf"):
    fig.savefig(f"{HERE}/fusedrate_sweep.{e}", dpi=160, bbox_inches="tight")
print(f"wrote:\n  {HERE}/fusedrate_sweep.png\n  {HERE}/fusedrate_sweep.pdf")
