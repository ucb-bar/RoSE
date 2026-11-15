"""Shapes, params, MACs and host latency of the RoSE ISCA'23 trail ResNets (ONNX)."""
import sys, glob, os, time, json
import numpy as np, onnx, onnxruntime as ort
from onnx import shape_inference, numpy_helper

def stats(path):
    m = shape_inference.infer_shapes(onnx.load(path))
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shapes = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    params = sum(a.size for a in inits.values())
    macs = 0; ops = {}
    for n in g.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
        if n.op_type == "Conv":
            w = inits[n.input[1]]; out = shapes.get(n.output[0])
            if out: macs += int(np.prod(out[1:])) * int(np.prod(w.shape[1:]))
        elif n.op_type in ("Gemm", "MatMul"):
            w = inits.get(n.input[1])
            if w is not None: macs += int(w.size)
    ins = [(i.name, shapes[i.name]) for i in g.input if i.name not in inits]
    outs = [(o.name, shapes[o.name]) for o in g.output]
    return dict(inputs=ins, outputs=outs, params=int(params), macs=int(macs), ops=ops)

res = {}
for p in sorted(glob.glob(sys.argv[1] + "/trail_resnet*_complex.onnx"), key=lambda s: int(s.split("resnet")[1].split("_")[0])):
    s = stats(p)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    i = sess.get_inputs()[0]
    shp = [d if isinstance(d, int) else 1 for d in i.shape]
    x = np.random.RandomState(0).randn(*shp).astype(np.float32)
    for _ in range(3): o = sess.run(None, {i.name: x})
    t = time.perf_counter(); N = 20
    for _ in range(N): o = sess.run(None, {i.name: x})
    s["host_ms_1thread"] = round((time.perf_counter() - t) / N * 1e3, 2)
    s["out_example"] = [np.round(a, 3).tolist() for a in o]
    res[os.path.basename(p)] = s
    print(os.path.basename(p), s["inputs"], s["outputs"], f"params={s['params']/1e6:.2f}M macs={s['macs']/1e9:.3f}G host={s['host_ms_1thread']}ms", s["ops"])
json.dump(res, open(sys.argv[2], "w"), indent=1)
