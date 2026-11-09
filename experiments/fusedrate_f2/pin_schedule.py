#!/usr/bin/env python3
"""Emit a WHOLE-MODEL-PINNED schedule: one network -> one hart -> one backend.

This is what the micro-ROS baseline does, expressed as a schedule JSON so it
runs under the already-validated XPU-RT runtime. It exists because the uROS
harness cannot build FusedSensorNet (harness_microros binds a single `.input`
per network and fused_full is multi-input), and because `preferred_hw` cannot
force the placement either: its penalty is capped at COMBO_PENALTY_CAP_MS =
100 ms while fused_full costs 291 ms on the gemmini hart, so the solver still
escapes to rvv.

Model of a pinned periodic net, chosen to match what rclc actually does:
instance k is released at k*period but runs only when the hart is free, i.e.
  start_k = max(k*period, end_{k-1})
and an instance whose start would fall outside the horizon is DROPPED rather
than queued.

*** THAT DROP RULE IS WRONG -- MEASURED AGAINST THE REAL rclc HARNESS ***
It was inferred from the dronet-rate sweep, where dronet never saturated, so
the assumption was never actually exercised. Measured 2026-10-18 against the
real `harness_microros` on the same cells (experiments/fusedrate_f2 §5.6):
rclc does NOT lose a period. It runs every released instance back-to-back and
simply falls further behind, so at 20 requested instances the real arm delivers
20/20 with worst-case lateness of **5.7 s**, where this model predicts 2/20
with lateness capped near 590 ms.

What the model DOES get right is the rate ceiling (saturation at ~1/exec_time:
1.6 Hz modelled vs 1.7-3.1 Hz measured) and the makespan of the co-pinned
aperiodic net (166.0 vs 165.4 ms, -0.4%). So it remains usable as a makespan
proxy and as a saturation detector; it is NOT usable for deadline-miss
magnitude or delivered instance counts. Prefer the real harness now that it
builds multi-input models.

Two nets pinned to the same hart interleave by release time (earliest first),
which is the closest static approximation to two executor threads sharing one
core.

Usage:
  pin_schedule.py <workload.json> <out.json> net=CPU_P#0 net2=CPU_E#0 ...
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

R = "/scratch/dima/rose-infra/RoSE/soc/sw/xpu-rt"
KIND_OF = {"CPU_P": "gemmini_q31", "CPU_E": "V256D128_rvv"}
RUNTIME_KIND = {"CPU_P": "gemmini_q31", "CPU_E": "rvv_f16"}


def profile_rows(hw: str, target: str, model: str) -> dict[int, dict]:
    pat = f"{R}/gen/profile/{hw}/{target}/{model}/*/*/topo_0/results.csv"
    m = glob.glob(pat)
    if not m:
        sys.exit(f"no profile for {model} on {hw}/{target} ({pat})")
    out = {}
    for r in csv.DictReader(open(max(m, key=os.path.getmtime))):
        try:
            out[int(r["dispatch_id"])] = dict(ms=float(r["mean_time_ns"]) / 1e6,
                                              module=r["module_name"])
        except (ValueError, KeyError):
            continue
    return out


def main(argv):
    wl_path, out_path, *pins = argv
    wl = json.load(open(wl_path))
    pin = dict(p.split("=", 1) for p in pins)
    prof_cfg = wl["hardware"]["profile"]
    target = prof_cfg.get("target", "firesim_f2_rocket_saturn")
    horizon = float(wl["horizon_ms"])

    # per-hart timeline of (release, net, inst, [(did, dur, module, dep)])
    jobs = []
    for net, info in wl["networks"].items():
        tgt = pin.get(net)
        if tgt is None:
            sys.exit(f"no pin given for network {net}")
        hw = KIND_OF[tgt.split("#")[0]]
        graph = json.load(open(os.path.join(R, info["dispatch_deps_path"])))["dispatches"]
        prof = profile_rows(hw, target, net)
        order = sorted(graph.items(), key=lambda kv: kv[1]["id"])
        period = float(info.get("period", 0.0) or 0.0)
        n_inst = int(info.get("num_instances", 1))
        for k in range(n_inst):
            jobs.append(dict(net=net, inst=k, tgt=tgt, hw=hw,
                             release=k * period, order=order, prof=prof))

    # per hart: run jobs in release order; a job starts when the hart frees up
    by_hart: dict[str, list] = {}
    for j in jobs:
        by_hart.setdefault(j["tgt"], []).append(j)

    disp: dict[str, dict] = {}
    for tgt, js in by_hart.items():
        js.sort(key=lambda j: (j["release"], j["net"], j["inst"]))
        free = 0.0
        for j in js:
            start = max(j["release"], free)
            if start >= horizon:
                # NOTE: measured to be wrong -- real rclc delays, never drops.
                # See the module docstring. Kept as-is so the published stage-4
                # cells remain reproducible from this file.
                continue
            t = start
            prev_key = None
            jobname = f"{j['net']}{j['inst']}" if j["release"] or j["inst"] else j["net"]
            for dname, dinfo in j["order"]:
                did = dinfo["id"]
                p = j["prof"].get(did)
                dur = p["ms"] if p else 0.0   # absent rows are zero-cost IR ops
                mod = p["module"] if p else f"{j['net']}${dname}"
                key = f"{jobname}_{dname}"
                e = dict(id=did, ordinal=dinfo.get("ordinal", 1), total=dinfo.get("total", 1),
                         dependencies=[f"{jobname}_{d}" for d in dinfo.get("dependencies", [])],
                         hardware_target=tgt, start_time=round(t, 6),
                         duration=round(dur, 6), job_name=jobname, module_name=mod)
                if prev_key is not None:
                    e["time_dependency"] = prev_key
                disp[key] = e
                t += dur
                prev_key = key
            free = t

    mk = max((v["start_time"] + v["duration"] for v in disp.values()), default=0.0)
    out = dict(dot_file="", dispatches=disp,
               metadata=dict(makespan=round(mk, 6), num_operations=len(disp),
                             machines=sorted(by_hart),
                             machine_combinations=[[m] for m in sorted(by_hart)],
                             profile_hw={k: KIND_OF[k] for k in
                                         sorted({t.split('#')[0] for t in by_hart})},
                             pinning={n: t for n, t in pin.items()},
                             note="whole-model pinned baseline (pin_schedule.py)"))
    json.dump(out, open(out_path, "w"), indent=1)
    inst = {}
    for v in disp.values():
        inst.setdefault(v["job_name"], [0, 1e18, 0.0])
        a = inst[v["job_name"]]; a[0] += 1
        a[1] = min(a[1], v["start_time"]); a[2] = max(a[2], v["start_time"] + v["duration"])
    print(f"  {out_path}: {len(disp)} dispatches, makespan {mk:.3f} ms")
    for n in sorted(inst, key=lambda s: (s.rstrip('0123456789'), int(s[len(s.rstrip('0123456789')):] or 0))):
        c, s, e = inst[n]
        print(f"     {n:18s} {c:4d} disp  {s:8.2f} -> {e:8.2f}  ({e-s:7.2f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
