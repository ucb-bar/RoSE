"""Per-run FireSim cycle totals for the trail ResNets: sum of the per-dispatch cycle column in the
uartlog profile (one cold inference, batch 1), per-op breakdown, verdict. ms assumes the 1 GHz target."""
import csv, glob, io, json, os, re, sys
R = "/scratch2/dima/rose_eval_rerun/fpga/runs"
PUB = {6: (77, 101), 11: (83, 108), 14: (85, 125), 18: (130, 185), 34: (225, 300)}
rows = {}
for d in sorted(glob.glob(f"{R}/tr*_*/")):
    tag = os.path.basename(d.rstrip("/")); u = os.path.join(d, "uartlog")
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    if not os.path.exists(u): rows[tag] = dict(state=meta.get("state"), job=meta.get("job_id")); continue
    t = open(u, errors="replace").read()
    m = re.search(r"dispatch_id,name,op,shape,cycles\n(.*?)=== MODELBLASTER_PROFILE_END", t, re.S)
    tot, byop = None, {}
    if m:
        tot = 0
        for r in csv.reader(io.StringIO(m.group(1).strip())):
            if len(r) < 5: continue
            c = int(r[-1]); tot += c; byop[r[2]] = byop.get(r[2], 0) + c
    v = re.search(r"MODELBLASTER_VERIFY === max_abs_err=(\d+)", t)
    rows[tag] = dict(state=meta.get("state"), job=meta.get("job_id"), cycles=tot, by_op=byop,
                     max_abs_err=int(v.group(1)) if v else None, passed="*** PASSED ***" in t)
json.dump(rows, open("/scratch2/dima/rose_eval_rerun/results/firesim_cycles.json", "w"), indent=1)
print("| Net | Scalar | RVV | Gemmini | Published BOOM+Gem / Rocket+Gem |\n|---|---|---|---|---|")
for n in [6, 11, 14, 18, 34]:
    cells = []
    for t in ["scalar", "rvv", "gemmini"]:
        r = rows.get(f"tr{n}_{t}")
        if not r: cells.append("pending")
        elif r.get("cycles"): cells.append(f"{r['cycles']/1e6:.2f} M ({r['cycles']/1e6:.2f} ms), job {r['job']}, err {r['max_abs_err']}")
        else: cells.append(f"{r.get('state')} (job {r.get('job')})")
    print(f"| ResNet{n} | " + " | ".join(cells) + f" | {PUB[n][0]} / {PUB[n][1]} ms |")
