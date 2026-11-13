#!/usr/bin/env python3
"""Final GateNet checkpoints: fp32 vs ModelBlaster int8 (per-tensor / per-channel, max / p99.99 calibration),
whole gates_v1 val + test splits, scored with the detector agent's own decode / match / PnP
(gates.det.post, gates.det.evaluate.match; read-only import). Threshold re-tuned per arm on val (max F1).

  outputs  extract the IR (ModelBlaster extract(quant="int8"), calibration = random TRAIN frames), check it
           against the golden, run it bit-exactly (mb_int8.run_ir) over a split; outputs saved to OUT/<tag>/
  hostfq   the detector agent's host fake-quant (gates/det/quant.py) over a split, for the host-vs-MB check
  score    per-frame records at a threshold sweep (val) and at the tuned / fixed thresholds (test);
           paired fp32-vs-arm deltas with frame-bootstrap and shard-cluster-bootstrap 95 % CIs
Isaac Lab env python (cv2, torch). Example:
  PI=/scratch2/dima/miniforge3/envs/env_isaaclab/bin/python
  $PI scripts/det_final.py outputs --tag c12e50 --arm pc_p9999 --split test
  $PI scripts/det_final.py score --tag c12e50 --arms fp32,pt_max,pc_max,pt_p9999,pc_p9999
"""
import argparse, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np

DET = "/scratch/dima/riskybird_train/detector"
sys.path.insert(0, DET)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EXP = "/scratch/dima/rose-infra/RoSE/experiments/racing_int8"
OUT = os.environ.get("DET_FINAL_OUT", "/scratch2/dima/riskybird_int8_final/det")
CKPTS = {
    "c12e50": "/scratch2/dima/riskybird_detector/final/gatenet_c12_160_e50/gatenet_c12_160_e50.pt",
}
INDEX = {"gates_v1": "/scratch2/dima/riskybird_detector/cache/index_gates_v1.pkl"}

# arm -> extract kwargs. n_cal frames drawn from the TRAIN split (rng 1, as the detector agent's quant.py).
ARMS = {
    "pt_max": dict(n_cal=32, per_channel=False, policy="max"),      # ModelBlaster default
    "pc_max": dict(n_cal=32, per_channel=True, policy="max"),
    "pt_p9999": dict(n_cal=128, per_channel=False, policy="p99.99"),
    "pc_p9999": dict(n_cal=128, per_channel=True, policy="p99.99"),
    # integer-only cat (MB_INT8_CAT_SHARED_SCALE=1: cat inputs share one scale -> byte copy)
    "pc_max_cs": dict(n_cal=32, per_channel=True, policy="max", cat_shared=True),
    "pt_max_cs": dict(n_cal=32, per_channel=False, policy="max", cat_shared=True),
}
THRS = [round(x, 3) for x in np.arange(0.15, 0.701, 0.025)]


def cfg_of(tag):
    return json.load(open(f"{OUT}/{tag}/meta.json")) if os.path.exists(f"{OUT}/{tag}/meta.json") else {}


def load_recs(tag, split, dataset="gates_v1"):
    idx = cfg_of(tag).get("index", INDEX.get(dataset))
    recs = pickle.load(open(idx, "rb"))
    return [r for r in recs if r["split"] == split]


def images(tag, split, geo, recs):
    from gates.det.data import make_cache
    os.makedirs(f"{OUT}/{tag}/cache", exist_ok=True)
    return make_cache(recs, geo, f"{OUT}/{tag}/cache/{split}_{geo.in_w}x{geo.h_img}_{len(recs)}.npy")


def batch_x(cache, geo, i0, i1):
    return np.stack([geo.image(np.asarray(cache[i])) for i in range(i0, i1)]).astype(np.float32)[:, None] / 255.0


def load_model(tag):
    from model import load_checkpoint
    import torch
    m = cfg_of(tag)
    model, geo, cfg = load_checkpoint(m.get("ckpt", CKPTS.get(tag)), "cpu")
    if m.get("model_obj"):       # e.g. qat_pc.py's fine-tuned BN-folded float module (same tuple forward)
        model = torch.load(m["model_obj"], map_location="cpu", weights_only=False)["model_obj"].eval()
    return model, geo, cfg


def calib(tag, geo, n):
    from gates.det.data import make_cache
    tr = load_recs(tag, "train")
    perm = np.random.default_rng(1).permutation(len(tr))[:128]
    sel = [tr[i] for i in perm]
    c = make_cache(sel, geo, f"{OUT}/{tag}/cache/calib128_{geo.in_w}x{geo.h_img}.npy")
    import torch
    return [torch.from_numpy(batch_x(c, geo, i, i + 1)) for i in range(n)], sel


def cmd_outputs(a):
    import torch
    import mb_int8 as M
    torch.set_num_threads(a.threads)
    model, geo, cfg = load_model(a.tag)
    recs = load_recs(a.tag, a.split if a.split != "none" else "val")
    cache = images(a.tag, a.split, geo, recs) if a.split != "none" else None
    d = f"{OUT}/{a.tag}"
    t0 = time.time()
    if a.arm == "fp32":
        hm = np.zeros((len(recs), 4, geo.out_h, geo.out_w), np.float32)
        paf = np.zeros((len(recs), 8, geo.out_h, geo.out_w), np.float32)
        with torch.no_grad():
            for i in range(0, len(recs), 64):
                j = min(i + 64, len(recs))
                h, p = model(torch.from_numpy(batch_x(cache, geo, i, j)))
                hm[i:j], paf[i:j] = h.numpy(), p.numpy()
        np.save(f"{d}/fp32_{a.split}_hm.npy", hm); np.save(f"{d}/fp32_{a.split}_paf.npy", paf)
        print(f"fp32 {a.split} {len(recs)} frames {time.time() - t0:.0f}s", flush=True)
        return
    kw = dict(ARMS[a.arm]); n = kw.pop("n_cal")
    d_ir = f"{EXP}/ir/det_final_{a.tag}/{a.arm}"
    if not os.path.exists(f"{d_ir}/io.npz"):
        cal, _ = calib(a.tag, geo, n)
        M.extract_ir(model, cal[0], cal, d_ir, **kw)
    n_gold = M.check_golden(d_ir)
    if a.split == "none":      # extract + golden check only
        print(f"{a.arm} IR ok ({n_gold} golden values) {d_ir}", flush=True)
        return
    ir, W = M.load_ir(d_ir)
    nm_in = (ir["input"].get("tensors") or [ir["input"]["tensor"]])[0]
    s_in = ir["tensors"][nm_in]["quant"]["scale"]
    s_out = M.out_scales(ir)
    assert len(s_out) == 2, f"expected 2 graph outputs (hm, paf), got {s_out}"
    hm = np.zeros((len(recs), 4, geo.out_h, geo.out_w), np.int8)
    paf = np.zeros((len(recs), 8, geo.out_h, geo.out_w), np.int8)
    for i in range(0, len(recs), a.chunk):
        j = min(i + a.chunk, len(recs))
        xq = np.clip(np.round(batch_x(cache, geo, i, j) / s_in), -128, 127).astype(np.int8)
        o = M.run_ir(ir, W, [xq])
        hm[i:j] = o[0].reshape(j - i, 4, geo.out_h, geo.out_w)
        paf[i:j] = o[1].reshape(j - i, 8, geo.out_h, geo.out_w)
        if i % (a.chunk * 50) == 0:
            print(f"{a.arm} {a.split} {j}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    np.save(f"{d}/{a.arm}_{a.split}_hm.npy", hm); np.save(f"{d}/{a.arm}_{a.split}_paf.npy", paf)
    json.dump(dict(s_in=s_in, s_hm=s_out[0], s_paf=s_out[1], golden_values=n_gold, ir=d_ir,
                   ops=sorted({o["op"] for o in ir["ops"]}), secs=time.time() - t0),
              open(f"{d}/{a.arm}_{a.split}_meta.json", "w"), indent=1)
    print(f"{a.arm} {a.split} done {time.time() - t0:.0f}s golden ok ({n_gold} values) scales in {s_in} hm {s_out[0]} paf {s_out[1]}", flush=True)


def cmd_hostfq(a):
    """Host fake-quant of the detector agent (gates/det/quant.py), same frames; arms as its evaluate --int8."""
    import torch
    from gates.det.quant import quantize_model
    torch.set_num_threads(a.threads)
    model, geo, cfg = load_model(a.tag)
    recs = load_recs(a.tag, a.split)
    cache = images(a.tag, a.split, geo, recs)
    tr = load_recs(a.tag, "train")
    perm = np.random.default_rng(1).permutation(len(tr))
    if a.arm == "host_pt":
        qm, _ = quantize_model(model, [tr[i] for i in perm[:32]], geo, "cpu")
    else:
        qm, _ = quantize_model(model, [tr[i] for i in perm[:128]], geo, "cpu", per_channel=True, pct=99.99)
    hm = np.zeros((len(recs), 4, geo.out_h, geo.out_w), np.float32)
    paf = np.zeros((len(recs), 8, geo.out_h, geo.out_w), np.float32)
    with torch.no_grad():
        for i in range(0, len(recs), 64):
            j = min(i + 64, len(recs))
            h, p = qm(torch.from_numpy(batch_x(cache, geo, i, j)))
            hm[i:j], paf[i:j] = h.numpy(), p.numpy()
    np.save(f"{OUT}/{a.tag}/{a.arm}_{a.split}_hm.npy", hm); np.save(f"{OUT}/{a.tag}/{a.arm}_{a.split}_paf.npy", paf)
    print(a.arm, a.split, "done", flush=True)


# ------------------------------------------------------------------ scoring

def load_out(tag, arm, split):
    d = f"{OUT}/{tag}"
    hm = np.load(f"{d}/{arm}_{split}_hm.npy", mmap_mode="r")
    paf = np.load(f"{d}/{arm}_{split}_paf.npy", mmap_mode="r")
    if hm.dtype == np.int8:
        m = json.load(open(f"{d}/{arm}_{split}_meta.json"))
        return hm, paf, m["s_hm"], m["s_paf"]
    return hm, paf, 1.0, 1.0


_G = {}


def _init(tag, arm, split):
    from model import load_checkpoint  # noqa: F401  (path setup)
    from gates.det.data import Geometry
    cfg = json.load(open(f"{OUT}/{tag}/meta.json")) if os.path.exists(f"{OUT}/{tag}/meta.json") else {}
    _G["geo"] = Geometry(cfg.get("in_w", 160), cfg.get("in_h", 128))
    _G["recs"] = load_recs(tag, split)
    _G["out"] = load_out(tag, arm, split)


def frame_preds(i, thr):
    from gates.det.post import decode
    hm, paf, sh, sp = _G["out"]
    y = np.concatenate([np.asarray(hm[i], np.float32) * sh, np.asarray(paf[i], np.float32) * sp], 0)
    return decode(y, _G["geo"], thr)


def score_frame(i, thr, keep_preds=False):
    """Compact per-frame record with the definitions of gates.det.evaluate.run."""
    from gates.det.evaluate import match
    from gates.det.post import pnp
    r = _G["recs"][i]
    pred = frame_preds(i, thr)
    m = match(pred, r["gates"])
    mg = {k: p for p, k in m}
    K = np.array(r["K"])
    gt = []
    for k, g in enumerate(r["gates"]):
        det = int((g["vis"] == 2).sum()) >= 3
        rec = dict(k=k, det=det, hit=k in mg, rng=float(g["range"]))
        if k in mg:
            p = pred[mg[k]]
            rec["cpx"] = [float(np.hypot(*(np.array(c[:2]) - g["px"][j]))) for j, c in p["corners"].items() if g["vis"][j] == 2]
            if det and len(p["corners"]) >= 3:
                est = pnp(p["corners"], K, g["inner"], *([r["dist"]] if r.get("dist") is not None else []))
                if est is not None:
                    t, tg = est["t"], np.array(g["t_cg"])
                    rg = float(np.linalg.norm(tg))
                    rec.update(pos=float(np.linalg.norm(t - tg)), rrel=abs(float(np.linalg.norm(t)) - rg) / rg,
                               t=t.tolist())
            if keep_preds:
                rec["corners"] = {int(j): [c[0], c[1]] for j, c in p["corners"].items()}
        if det or k in mg:
            gt.append(rec)
    return dict(n_pred=len(pred), tp=len(m), gt=gt)


def _score_chunk(args):
    i0, i1, thrs, keep = args
    return [[score_frame(i, t, keep) for t in thrs] for i in range(i0, i1)]


def score_split(tag, arm, split, thrs, keep=False, procs=24):
    n = len(load_recs(tag, split))
    step = max(1, n // (procs * 4))
    with Pool(procs, initializer=_init, initargs=(tag, arm, split)) as pool:
        parts = pool.map(_score_chunk, [(i, min(i + step, n), thrs, keep) for i in range(0, n, step)])
    rows = [r for p in parts for r in p]          # rows[frame][thr]
    return {t: [rows[f][k] for f in range(n)] for k, t in enumerate(thrs)}


def agg(frames, mask=None):
    idx = range(len(frames)) if mask is None else np.nonzero(mask)[0]
    npred = tp = ndet = hit = 0
    cpx, pos, rrel = [], [], []
    for f in idx:
        fr = frames[f]
        npred += fr["n_pred"]; tp += fr["tp"]
        for g in fr["gt"]:
            if g["det"]:
                ndet += 1; hit += g["hit"]
            cpx += g.get("cpx", [])
            if "pos" in g:
                pos.append(g["pos"]); rrel.append(g["rrel"])
    P = tp / max(npred, 1); R = hit / max(ndet, 1)
    med = lambda v: float(np.median(v)) if v else float("nan")
    return dict(recall=R, precision=P, f1=2 * P * R / max(P + R, 1e-9), n_gt=ndet, n_pred=npred,
                corner_px_med=med(cpx), corner_px_mean=float(np.mean(cpx)) if cpx else float("nan"),
                pos_m_med=med(pos), range_rel_med=med(rrel), n_pose=len(pos))


def counts(frames):
    """(F, 4) per frame: tp, n_pred, hit, ndet -- for bootstraps."""
    return np.array([[f["tp"], f["n_pred"], sum(g["hit"] for g in f["gt"] if g["det"]),
                      sum(1 for g in f["gt"] if g["det"])] for f in frames], np.float64)


def prf(C):
    P = C[:, 0].sum() / max(C[:, 1].sum(), 1); R = C[:, 2].sum() / max(C[:, 3].sum(), 1)
    return np.array([R, P, 2 * P * R / max(P + R, 1e-9)])


def paired_ci(CA, CB, groups, n_boot=2000, seed=0):
    """Deltas (B - A) of recall, precision, F1 with a frame bootstrap and a cluster (shard) bootstrap."""
    rng = np.random.default_rng(seed)
    d = prf(CB) - prf(CA)
    F = len(CA)
    fb = []
    for _ in range(n_boot):
        s = rng.integers(F, size=F)
        fb.append(prf(CB[s]) - prf(CA[s]))
    ug = np.unique(groups)
    gi = {g: np.nonzero(groups == g)[0] for g in ug}
    cb = []
    for _ in range(n_boot):
        s = np.concatenate([gi[g] for g in rng.choice(ug, size=len(ug))])
        cb.append(prf(CB[s]) - prf(CA[s]))
    fb, cb = np.array(fb), np.array(cb)
    out = {}
    for k, nm in enumerate(("recall", "precision", "f1")):
        out[nm] = dict(delta=float(d[k]), ci_frame=[float(np.percentile(fb[:, k], 2.5)), float(np.percentile(fb[:, k], 97.5))],
                       ci_cluster=[float(np.percentile(cb[:, k], 2.5)), float(np.percentile(cb[:, k], 97.5))])
    return out


def cmd_score(a):
    tag = a.tag
    arms = a.arms.split(",")
    res = {}
    rf = f"{EXP}/results/det_final_{tag}{a.suffix}.json"
    if os.path.exists(rf):
        res = json.load(open(rf))
    val = load_recs(tag, "val"); test = load_recs(tag, "test")
    fam_test = np.array([r["family"] for r in test]); grp_test = np.array([r["job"] for r in test])
    frames_test = {}
    for arm in arms:
        t0 = time.time()
        sv = score_split(tag, arm, "val", THRS, procs=a.procs)
        sweep = {str(t): agg(sv[t]) for t in THRS}
        best_t = max(THRS, key=lambda t: sweep[str(t)]["f1"])
        thr_list = sorted({0.3, best_t} | ({float(a.fixed_thr)} if a.fixed_thr else set()))
        st = score_split(tag, arm, "test", thr_list, keep=True, procs=a.procs)
        r = dict(val_sweep=sweep, thr_val_best=best_t)
        for t in thr_list:
            fr = st[t]
            r[f"test@{t}"] = dict(all=agg(fr), **{f"family={f}": agg(fr, fam_test == f) for f in sorted(set(fam_test))})
        r["test_tuned"] = r[f"test@{best_t}"]
        frames_test[arm] = {t: st[t] for t in thr_list}
        res[arm] = r
        print(arm, f"val-best thr {best_t} (val F1 {sweep[str(best_t)]['f1']:.4f})",
              json.dumps({k: round(v, 4) for k, v in r['test_tuned']['all'].items() if isinstance(v, float)}),
              f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(rf, "w"), indent=1)
    # paired deltas vs fp32 at (a) each arm's own tuned threshold vs fp32's tuned, (b) both at 0.3
    R = a.ref
    if R in frames_test:
        tf = res[R]["thr_val_best"]
        for arm in arms:
            if arm == R:
                continue
            ta = res[arm]["thr_val_best"]
            pr = {}
            for nm, (A, B) in {"tuned": (frames_test[R][tf], frames_test[arm][ta]),
                               "thr0.3": (frames_test[R][0.3], frames_test[arm][0.3])}.items():
                CA, CB = counts(A), counts(B)
                pr[nm] = dict(all=paired_ci(CA, CB, grp_test))
                for f in sorted(set(fam_test)):
                    m = fam_test == f
                    pr[nm][f"family={f}"] = paired_ci(CA[m], CB[m], grp_test[m], n_boot=1000)
                pr[nm]["geometry"] = paired_geom(A, B, test)
            res[arm]["paired_vs_fp32"] = pr
            print(arm, "paired tuned F1", json.dumps(pr["tuned"]["all"]["f1"]), "geom", json.dumps(pr["tuned"]["geometry"]), flush=True)
        json.dump(res, open(rf, "w"), indent=1)


def paired_geom(A, B, recs):
    """GT gates matched in both arms (same GT index order, kept list): corner shift and PnP difference."""
    sh, dp, dr = [], [], []
    for fa, fb, r in zip(A, B, recs):
        # rebuild per-GT maps: the gt lists contain (det or hit) gates in GT order; align by position in r["gates"]
        ia = _gt_map(fa, r); ib = _gt_map(fb, r)
        for k in set(ia) & set(ib):
            ga, gb = ia[k], ib[k]
            if not (ga["hit"] and gb["hit"]):
                continue
            for j in set(ga.get("corners", {})) & set(gb.get("corners", {})):
                sh.append(float(np.hypot(*(np.array(ga["corners"][j]) - np.array(gb["corners"][j])))))
            if "t" in ga and "t" in gb:
                ta, tb = np.array(ga["t"]), np.array(gb["t"])
                dp.append(float(np.linalg.norm(ta - tb)))
                dr.append(abs(float(np.linalg.norm(ta) - np.linalg.norm(tb))) / float(np.linalg.norm(r["gates"][k]["t_cg"])))
    q = lambda v, p: float(np.percentile(v, p)) if v else float("nan")
    return dict(n_gates_both=len(dp), corner_shift_px=dict(median=q(sh, 50), p90=q(sh, 90), n=len(sh)),
                pnp_dpos_m=dict(median=q(dp, 50), p90=q(dp, 90)), range_diff_rel=dict(median=q(dr, 50), p90=q(dr, 90)))


def _gt_map(fr, r):
    return {g["k"]: g for g in fr["gt"]}


def cmd_agree(a):
    """Raw-output agreement of two arms on a split (e.g. host fake-quant vs ModelBlaster golden)."""
    A = load_out(a.tag, a.arm, a.split); B = load_out(a.tag, a.arm2, a.split)
    res = {}
    for k, nm in ((0, "hm"), (1, "paf")):
        x = np.asarray(A[k], np.float32) * (A[2] if k == 0 else A[3])
        y = np.asarray(B[k], np.float32) * (B[2] if k == 0 else B[3])
        d = np.abs(x - y)
        res[nm] = dict(max_abs=float(d.max()), mean_abs=float(d.mean()), p99_abs=float(np.percentile(d[::7], 99)),
                       ref_absmax=float(np.abs(x).max()),
                       lsb_b=(B[2] if k == 0 else B[3]))
        if nm == "hm":
            sx, sy = 1 / (1 + np.exp(-x)), 1 / (1 + np.exp(-y))
            res["hm_sigmoid"] = dict(max_abs=float(np.abs(sx - sy).max()), mean_abs=float(np.abs(sx - sy).mean()),
                                     frac_above_0p3_differs=float(((sx > 0.3) != (sy > 0.3)).mean()))
    print(json.dumps(res, indent=1))
    rf = f"{EXP}/results/det_final_{a.tag}_agree.json"
    allr = json.load(open(rf)) if os.path.exists(rf) else {}
    allr[f"{a.arm}_vs_{a.arm2}_{a.split}"] = res
    json.dump(allr, open(rf, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["outputs", "hostfq", "score", "agree", "meta"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", default="fp32")
    ap.add_argument("--arm2", default="")
    ap.add_argument("--arms", default="fp32," + ",".join(ARMS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--fixed-thr", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--ref", default="fp32", help="paired reference arm for score")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--index", default="")
    ap.add_argument("--model-obj", default="")
    ap.add_argument("--in-w", type=int, default=160)
    ap.add_argument("--in-h", type=int, default=128)
    a = ap.parse_args()
    if a.cmd == "meta":      # register a tag: checkpoint + index (e.g. the v2 model)
        os.makedirs(f"{OUT}/{a.tag}", exist_ok=True)
        json.dump(dict(ckpt=a.ckpt, index=a.index, in_w=a.in_w, in_h=a.in_h, model_obj=a.model_obj),
                  open(f"{OUT}/{a.tag}/meta.json", "w"), indent=1)
    else:
        os.makedirs(f"{OUT}/{a.tag}", exist_ok=True)
        dict(outputs=cmd_outputs, hostfq=cmd_hostfq, score=cmd_score, agree=cmd_agree)[a.cmd](a)
