#!/usr/bin/env python3
"""Trained racing planners (DAgger inits + stage-7 RL fine-tunes): fp32 vs ModelBlaster int8, outputs as a tuple
(cost, traj: two graph outputs with their own scales; the published model.py already returns the tuple).

open    open-loop on planner_bc_v1 packed/geom/test.npz (1,419 held-out frames, whole held-out scenes): ADE/FDE of the
        deployed (argmin-cost) hypothesis vs the geometric expert's label, hypothesis agreement with fp32, chosen-trajectory
        difference int8 vs fp32; paired deltas with frame- and job-cluster-bootstrap CIs.
closed  state-only planners in the vectorised fast sim (rl/evaluate.py: 29 held-out arena layouts x reps, official starts,
        deterministic, same DR draws for every policy), with the network replaced by the bit-exact int8 executor.
Calibration: 32 TRAIN frames of planner_bc_v1 (packed/geom/train.npz, rng 0), image + state.
Isaac Lab env python, PYTHONPATH=/scratch/dima/racing_mb.
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn

PL = "/scratch/dima/riskybird_train/planner"
RL = "/scratch/dima/riskybird_train/rl"
sys.path.insert(0, PL)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as PM  # noqa: E402
import mb_int8 as M  # noqa: E402

EXP = "/scratch/dima/rose-infra/RoSE/experiments/racing_int8"
BC = "/scratch2/dima/riskybird_datasets/planner_bc_v1/packed/geom"
CK = {
    "rl_noimg": "/scratch2/dima/riskybird_rl/eval/ckpts/rl_noimg_s0_final.pt",
    "init_noimg": "/scratch2/dima/riskybird_planner/dagger_noimg_v1/model_3/best.pt",
    "rl_img_s1": "/scratch2/dima/riskybird_rl/eval/ckpts/rl_img_s1_final.pt",
    "rl_img_s0_it1600": "/scratch2/dima/riskybird_rl/eval/ckpts/img_s0_it01600.pt",
    "init_img": "/scratch2/dima/riskybird_planner/dagger_img_v1/model_2/best.pt",
}
ARMS = {
    "pt": dict(),
    "pc": dict(per_channel=True),
    "pt_fp16out": dict(fp16_op_names={"net.cost_out", "net.traj_out"}),
    "pc_fp16out": dict(per_channel=True, fp16_op_names={"net.cost_out", "net.traj_out"}),
    "pc_cs": dict(per_channel=True, cat_shared=True),            # integer-only cat (image planner)
    "pt_cs": dict(cat_shared=True),
}


class WrapImg(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, img, state):
        return self.net(img, state)


class WrapState(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, state):
        n = self.net
        h = n.head(n.st_fc(state))
        return n.cost_out(h), n.traj_out(h)


def load_ck(name):
    ck = torch.load(CK[name], map_location="cpu", weights_only=False)
    net = PM.build(ck["size"], tuple(ck["img_hw"]), use_image=ck["use_image"])
    net.load_state_dict(ck["model"]); net.eval()
    return net, ck


def bc(split):
    z = np.load(f"{BC}/{split}.npz")
    return (torch.from_numpy(z["img96"].astype(np.float32) / 255.0).unsqueeze(1), torch.from_numpy(z["state"]),
            torch.from_numpy(z["traj"]), z["job"])


def make_ir(name, arm, n_cal=32):
    net, ck = load_ck(name)
    d = f"{EXP}/ir/plan_final_{name}/{arm}"
    if not os.path.exists(f"{d}/io.npz"):
        I, S, _, _ = bc("train")
        idx = np.random.default_rng(0).permutation(len(S))[:n_cal]
        w = (WrapImg if ck["use_image"] else WrapState)(net).eval()
        cal = [((I[i:i + 1], S[i:i + 1]) if ck["use_image"] else (S[i:i + 1],)) for i in idx]
        kw = dict(ARMS[arm])
        M.extract_ir(w, cal[0] if len(cal[0]) > 1 else cal[0][0], [c if len(c) > 1 else c[0] for c in cal], d, **kw)
    return d, M.check_golden(d)


class Int8Planner(nn.Module):
    """Drop-in for the planner network: (img or None, state) -> (cost, traj) float tensors, via the int8 IR."""

    def __init__(self, d, use_image):
        super().__init__()
        self.ir, self.W = M.load_ir(d)
        self.use_image = use_image
        self.in_names = self.ir["input"].get("tensors") or [self.ir["input"]["tensor"]]
        self.s_in = [self.ir["tensors"][n]["quant"]["scale"] for n in self.in_names]
        self.s_out = M.out_scales(self.ir)

    def forward(self, img, state):
        dev = state.device
        xs = ([img] if len(self.in_names) == 2 else []) + [state]
        q = [np.clip(np.round(x.detach().float().cpu().numpy() / s), -128, 127).astype(np.int8) for x, s in zip(xs, self.s_in)]
        outs = M.run_ir(self.ir, self.W, q)
        f = [torch.from_numpy((o.astype(np.float32) * s if o.dtype == np.int8 else o.astype(np.float32)).reshape(len(state), -1)).to(dev)
             for o, s in zip(outs, self.s_out)]
        return f[0], f[1]


def metrics(raw, tgt):
    traj, cost = PM.decode_output(raw)
    d = (traj[..., :3] - tgt[:, None, :, :3]).norm(dim=-1)
    sel = cost.argmin(1); ar = torch.arange(len(sel))
    return d[ar, sel].mean(1), d[ar, sel, -1], sel, traj, cost


def boot(fn, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed); N = len(groups)
    fr = [fn(rng.integers(N, size=N)) for _ in range(n)]
    ug = np.unique(groups); gi = {g: np.nonzero(groups == g)[0] for g in ug}
    cl = [fn(np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])) for _ in range(n)]
    p = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(ci_frame=p(fr), ci_cluster=p(cl))


def cmd_open(a):
    I, S, T, job = bc("test")
    rf = f"{EXP}/results/plan_final_open.json"
    res = json.load(open(rf)) if os.path.exists(rf) else {}
    for name in a.ckpts.split(","):
        net, ck = load_ck(name)
        img = I if ck["use_image"] else None
        with torch.no_grad():
            raw32 = net(img, S)
        a32, f32, s32, t32, c32 = metrics(raw32, T)
        srt = c32.sort(1).values
        r = dict(fp32=dict(ADE_sel=a32.mean().item(), FDE_sel=f32.mean().item(), n=len(S),
                           cost_gap_med=float((srt[:, 1] - srt[:, 0]).median())))
        for arm in a.arms.split(","):
            t0 = time.time()
            try:
                d, ng = make_ir(name, arm)
            except Exception as e:  # noqa: BLE001
                r[arm] = dict(error=repr(e)[:500]); print(name, arm, "ERROR", e, flush=True); continue
            q = Int8Planner(d, ck["use_image"])
            with torch.no_grad():
                raw8 = q(img, S)
            a8, f8, s8, t8, c8 = metrics(raw8, T)
            ar = torch.arange(len(S))
            dt = (t8[ar, s8, :, :3] - t32[ar, s32, :, :3]).norm(dim=-1)
            dA = (a8 - a32).numpy(); dF = (f8 - f32).numpy(); ag = (s8 == s32).float().numpy()
            r[arm] = dict(ADE_sel=a8.mean().item(), FDE_sel=f8.mean().item(),
                          dADE=float(dA.mean()), dADE_ci=boot(lambda s: dA[s].mean(), job),
                          dFDE=float(dF.mean()), dFDE_ci=boot(lambda s: dF[s].mean(), job),
                          agree=float(ag.mean()), agree_ci=boot(lambda s: ag[s].mean(), job),
                          dtraj_ADE=float(dt.mean()), dtraj_FDE=float(dt[:, -1].mean()),
                          dtraj_ADE_agree=float(dt[s8 == s32].mean()) if (s8 == s32).any() else float("nan"),
                          max_abs_cost=float((c8 - c32).abs().max()), golden_values=ng, out_scales=M.out_scales(q.ir),
                          ops=sorted({o["op"] for o in q.ir["ops"]}), secs=time.time() - t0)
            print(name, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r[arm].items()
                                         if not isinstance(v, (dict, list))}), flush=True)
        res[name] = {**res.get(name, {}), **r}        # keep arms from earlier runs
        json.dump(res, open(rf, "w"), indent=1)


def cmd_closed(a):
    """rl/evaluate.py's held-out protocol; every policy (fp32 and each int8 arm) on the same episodes."""
    sys.path.insert(0, RL)
    sys.path[1:1] = ["/scratch/dima/riskybird_train/vecenv", PL, "/scratch/dima/riskybird_train/pipeline"]
    import evaluate as EV
    import common as C
    dev = "cuda:0"
    lays = EV.held_out_layouts(a.per_fam, "arena")
    L = len(lays)
    tracks = [i % L for i in range(L * a.reps)]
    RLEnv = C.make_env_class()
    env = RLEnv(num_envs=len(tracks), layouts=lays, render=False, render_every=4, seed=a.seed, dr=bool(a.dr),
                noise=True, alpha=1.0, sim_kwargs=dict(eval_mode=True, graph=True), gate_kwargs={})
    out = open(f"{EXP}/results/plan_final_closed.jsonl", "a")
    for name in a.ckpts.split(","):
        net, ck = load_ck(name)
        assert not ck["use_image"], "closed loop here is state-only (no rendering)"
        for arm in ["fp32"] + a.arms.split(","):
            if arm == "fp32":
                pnet = net.to(dev)
            else:
                d, _ = make_ir(name, arm)
                pnet = Int8Planner(d, False)
            actor = C.Actor(pnet, dev)

            def fn(obs, env, actor=actor):
                st, v0 = env.planner_state()
                k, x, _ = actor.act(obs["image"], st, v0, deterministic=True)
                return actor.env_action(x, v0)
            t0 = time.time()
            res = EV.run_policy(env, fn, tracks, a.seed)
            for i, r in enumerate(res):
                r.update(ckpt=name, arm=arm, dr=a.dr, rep=i // L, family=lays[r["layout"]][1]["family"],
                         layout_seed=lays[r["layout"]][1]["seed"], seed=a.seed)
                out.write(json.dumps(r) + "\n")
            out.flush()
            succ = np.mean([r["success"] for r in res])
            laps = [r["first_lap"] for r in res if r["first_lap"] == r["first_lap"]]
            print(f"{name} {arm} dr={a.dr} n={len(res)} success {succ:.3f} lap {np.mean(laps) if laps else float('nan'):.2f} "
                  f"({len(laps)}) wall {time.time() - t0:.0f}s", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["open", "closed"])
    ap.add_argument("--ckpts", default=",".join(CK))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--dr", type=int, default=0)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--per-fam", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    torch.set_num_threads(8)
    cmd_open(a) if a.cmd == "open" else cmd_closed(a)
