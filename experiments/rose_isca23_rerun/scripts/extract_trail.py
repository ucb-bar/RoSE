"""int8 IR of a trail ResNet through ModelBlaster's own extract(). No AE dataset exists on disk, so
calibration uses synthetic [0,1] images (smooth gradients + noise): cycle counts are the point,
not accuracy. Logits output (two 3-class heads); softmax/argmax stays host-side."""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/scratch2/dima/rose_eval_rerun/mb")
import trailnet as T
ap = argparse.ArgumentParser(); ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--ncal", type=int, default=16)
a = ap.parse_args()
os.environ["MB_INT8_CLAMP_AWARE_RANGES"] = "1"
from modelblaster.pipeline.extract_graph import extract
m = T.load_onnx(a.depth, f"/scratch2/dima/rose_eval_rerun/models/trail_resnet{a.depth}_complex.onnx")
rs = np.random.RandomState(0)
yy, xx = np.meshgrid(np.linspace(0, 1, 56), np.linspace(0, 1, 56), indexing="ij")
cal = []
for i in range(a.ncal):
    base = np.stack([rs.rand() * yy + rs.rand() * xx for _ in range(3)]) / 2
    img = np.clip(base + 0.25 * rs.rand(3, 56, 56), 0, 1).astype(np.float32)
    cal.append(torch.from_numpy(img)[None])
extract(m, cal[0], name=f"trail{a.depth}", out_dir=a.out, quant="int8", calibration_samples=cal)
print("done", a.out)
