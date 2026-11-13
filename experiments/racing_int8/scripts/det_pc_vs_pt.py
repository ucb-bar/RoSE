#!/usr/bin/env python3
"""Paired per-channel vs per-tensor (each at its own val-tuned threshold, and both at 0.35) on the test split."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import det_final as D
tag = sys.argv[1] if len(sys.argv) > 1 else "c12e50"
res = json.load(open(f"{D.EXP}/results/det_final_{tag}.json"))
test = D.load_recs(tag, "test"); grp = np.array([r["job"] for r in test])
out = {}
for A, B in (("pt_max", "pc_max"), ("pt_p9999", "pc_p9999"), ("pc_max", "pc_p9999"), ("pc_max", "pc_max_cs")):
    if A not in res or B not in res:
        continue
    ta, tb = res[A]["thr_val_best"], res[B]["thr_val_best"]
    FA = D.score_split(tag, A, "test", sorted({ta, 0.35}), procs=20)
    FB = D.score_split(tag, B, "test", sorted({tb, 0.35}), procs=20)
    out[f"{B}_minus_{A}"] = dict(tuned=D.paired_ci(D.counts(FA[ta]), D.counts(FB[tb]), grp),
                                  thr0_35=D.paired_ci(D.counts(FA[0.35]), D.counts(FB[0.35]), grp))
    print(B, "-", A, json.dumps({k: {m: round(v[m]["delta"], 4) for m in v} for k, v in out[f'{B}_minus_{A}'].items()}),
          json.dumps({k: v["f1"]["ci_cluster"] for k, v in out[f'{B}_minus_{A}'].items()}), flush=True)
json.dump(out, open(f"{D.EXP}/results/det_final_{tag}_pc_vs_pt.json", "w"), indent=1)
