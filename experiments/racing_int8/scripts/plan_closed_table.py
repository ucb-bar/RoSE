#!/usr/bin/env python3
"""Table for plan_final.py closed: success / crash / lap per (ckpt, arm, dr); paired int8-vs-fp32 deltas over the same
episodes (layout, rep, seed), 95 % CIs from a cluster bootstrap over layouts (4000 draws), as rl/analyze.py does."""
import json, sys
from collections import defaultdict

import numpy as np

f = sys.argv[1] if len(sys.argv) > 1 else "/scratch/dima/rose-infra/RoSE/experiments/racing_int8/results/plan_final_closed.jsonl"
rows = [json.loads(l) for l in open(f)]
by = defaultdict(dict)
for r in rows:
    by[(r["ckpt"], r["dr"], r["arm"])][(r["layout"], r["rep"], r["seed"])] = r


def boot(keys, fa, fb, stat, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    lays = sorted({k[0] for k in keys}); gi = {l: [k for k in keys if k[0] == l] for l in lays}
    out = []
    for _ in range(n):
        ks = [k for l in rng.choice(lays, len(lays)) for k in gi[l]]
        v = stat(ks, fa, fb)
        if v == v:
            out.append(v)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if out else [float("nan")] * 2


def dsucc(ks, A, B):
    return np.mean([B[k]["success"] for k in ks]) - np.mean([A[k]["success"] for k in ks])


def dlap(ks, A, B):
    v = [B[k]["first_lap"] - A[k]["first_lap"] for k in ks if A[k]["success"] and B[k]["success"]]
    return float(np.mean(v)) if v else float("nan")


print("| ckpt | DR | arm | n | success | crash | lap s (n) | paired success delta [95% CI] | paired lap delta s [95% CI] (n both) |")
print("|---|---|---|---|---|---|---|---|---|")
for (ck, dr, arm) in sorted(by, key=lambda t: (t[0], t[1], t[2] != "fp32", t[2])):
    B = by[(ck, dr, arm)]
    succ = np.mean([r["success"] for r in B.values()]); cr = np.mean([r["crash"] for r in B.values()])
    laps = [r["first_lap"] for r in B.values() if r["success"]]
    line = f"| {ck} | {dr} | {arm} | {len(B)} | {succ:.3f} | {cr:.3f} | {np.mean(laps):.2f} ({len(laps)}) |"
    A = by.get((ck, dr, "fp32"))
    if arm != "fp32" and A:
        ks = sorted(set(A) & set(B))
        ds = dsucc(ks, A, B); dl = dlap(ks, A, B)
        nb = sum(1 for k in ks if A[k]["success"] and B[k]["success"])
        cs = boot(ks, A, B, dsucc); cl = boot(ks, A, B, dlap)
        line += f" {ds:+.3f} [{cs[0]:+.3f}, {cs[1]:+.3f}] | {dl:+.2f} [{cl[0]:+.2f}, {cl[1]:+.2f}] ({nb}) |"
    else:
        line += " | |"
    print(line)
