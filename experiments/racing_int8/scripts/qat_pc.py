#!/usr/bin/env python3
"""Per-channel QAT of a split-head GateNet in the deployed integer-only scheme, then ModelBlaster re-extracts it.

Fake-quant model = what ModelBlaster `extract(quant="int8", per_channel=True)` + MB_INT8_CAT_SHARED_SCALE=1 deploys:
BN folded into each conv (gates/det/quant.py fold_bn); weights per-output-channel symmetric max|w|/127 (STE);
input on the 1/127 grid; every conv(+ReLU) output quantised symmetric with an EMA max-abs range (STE), and the three
U-Net skip groups {e3, e2}, {d2, e1}, {d1, e0} share ONE scale (the max of the group), as the shared-scale cat does.
Head outputs (heatmap logits, PAFs) each keep their own scale (tuple outputs). Loss = the detector agent's focal + PAF
loss (gates/det/train.py) on its own augmentation. Ranges are frozen for the last epoch. The fine-tuned float model
(BN-folded, plain convs, tuple forward) is saved for det_final.py (`--model-obj`-style: meta key "model_obj").

  env_isaaclab python qat_pc.py --ckpt <v2 best.pt> --index <index_gates_v2.pkl> --out <dir> [--epochs 4]
"""
import argparse, copy, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn

DET = "/scratch/dima/riskybird_train/detector"
sys.path.insert(0, DET)
from gates.det.data import GateDataset, Geometry, build_index, make_cache  # noqa: E402
from gates.det.model import joined  # noqa: E402
from gates.det.quant import fold_bn  # noqa: E402
from gates.det.train import focal, paf_loss  # noqa: E402
from model import load_checkpoint  # noqa: E402


class STEQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        return torch.clamp(torch.round(x / s), -127, 127) * s

    @staticmethod
    def backward(ctx, g):
        return g, None


class Group:
    def __init__(self):
        self.members = []

    def amax(self):
        return torch.stack([m.amax for m in self.members]).max()


class QConv(nn.Module):
    """conv (+ReLU) with per-channel fake-quant weights and a fake-quant output on its (group's) range."""

    def __init__(self, seq, momentum=0.05):
        super().__init__()
        self.seq = seq
        self.register_buffer("amax", torch.tensor(0.0))
        self.mom, self.frozen, self.group = momentum, False, None

    def forward(self, x):
        conv = self.seq[0]
        s_w = conv.weight.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12) / 127.0
        w = STEQ.apply(conv.weight, s_w)
        y = nn.functional.conv2d(x, w, conv.bias, conv.stride, conv.padding)
        for m in list(self.seq)[1:]:
            y = m(y)
        if self.training and not self.frozen:
            cur = y.detach().abs().max()
            self.amax.copy_(cur if self.amax == 0 else (1 - self.mom) * self.amax + self.mom * cur)
        a = self.group.amax() if self.group is not None else self.amax
        return STEQ.apply(y, a.clamp(min=1e-8) / 127.0)


def make_qat(model):
    m = fold_bn(model)
    q = {}

    def rec(mod, prefix=""):
        for name, ch in list(mod.named_children()):
            full = f"{prefix}{name}"
            if isinstance(ch, nn.Sequential) and len(ch) and isinstance(ch[0], nn.Conv2d):
                w = QConv(ch); setattr(mod, name, w); q[full] = w
            elif isinstance(ch, nn.Conv2d):
                w = QConv(nn.Sequential(ch)); setattr(mod, name, w); q[full] = w
            else:
                rec(ch, full + ".")
    rec(m)
    # shared-scale groups (the cat inputs, walked back to the producing conv)
    for names in (("e3.2", "e2.1"), ("d2", "e1.1"), ("d1", "e0")):
        g = Group()
        for n in names:
            g.members.append(q[n]); q[n].group = g

    class InQ(nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner = inner

        def forward(self, x):
            return self.inner(STEQ.apply(x, torch.tensor(1.0 / 127.0, device=x.device)))
    return InQ(m), q


def export_float(qm):
    m = copy.deepcopy(qm.inner).cpu().eval()

    def rec(mod):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, QConv):
                setattr(mod, name, ch.seq if len(ch.seq) > 1 else ch.seq[0])
            else:
                rec(ch)
    rec(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--cache-dir", default="/scratch2/dima/riskybird_detector/cache_v2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, geo, cfg = load_checkpoint(a.ckpt, "cpu")
    recs = build_index(None, a.index)
    tr = [r for r in recs if r["split"] == "train"]
    va = [r for r in recs if r["split"] == "val"]
    va = [va[i] for i in np.random.default_rng(0).permutation(len(va))[:2000]]
    tag = f"{geo.in_w}x{geo.h_img}_{len(tr)}_{len(va)}"
    ctr = make_cache(tr, geo, os.path.join(a.cache_dir, f"train_{tag}.npy"))
    cva = make_cache(va, geo, os.path.join(a.cache_dir, f"val_{tag}.npy"))
    dev = "cuda"
    qm, qs = make_qat(model)
    qm = qm.to(dev)
    dl = torch.utils.data.DataLoader(GateDataset(tr, geo, augment=True, cache=ctr), batch_size=a.bs, shuffle=True,
                                     num_workers=10, drop_last=True, persistent_workers=True)
    dv = torch.utils.data.DataLoader(GateDataset(va, geo, cache=cva), batch_size=a.bs, num_workers=6)
    qm.train()
    with torch.no_grad():                       # initialise ranges on 32 (augmented) training batches' first frames
        for i, (x, _, _, _) in enumerate(dl):
            qm(x[:1].to(dev))
            if i >= 31:
                break
    opt = torch.optim.AdamW(qm.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(dl))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def val():
        qm.eval(); vl = []
        with torch.no_grad():
            for x, hm, paf, _ in dv:
                y = joined(qm(x.to(dev))).float()
                vl.append([focal(y[:, :4], hm.to(dev)).item(), paf_loss(y[:, 4:], paf.to(dev)).item()])
        qm.train()
        return np.mean(vl, 0).tolist()
    print("qat start val (fake-quant)", val(), flush=True)
    for ep in range(a.epochs):
        if ep == a.epochs - 1:
            for m in qs.values():
                m.frozen = True
        t0 = time.time(); tl = []
        for x, hm, paf, _ in dl:
            x, hm, paf = x.to(dev, non_blocking=True), hm.to(dev), paf.to(dev)
            y = joined(qm(x))
            loss = focal(y[:, :4], hm) + paf_loss(y[:, 4:], paf)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(qm.parameters(), 5.0)
            opt.step(); sched.step(); tl.append(loss.item())
        rec = dict(epoch=ep, train=float(np.mean(tl)), val=val(), s=time.time() - t0)
        print("QAT", json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    fm = export_float(qm)
    torch.save(dict(model_obj=fm, cfg=cfg, qat=vars(a)), os.path.join(a.out, "qat_float.pt"))
    print("saved", os.path.join(a.out, "qat_float.pt"), flush=True)


if __name__ == "__main__":
    main()
