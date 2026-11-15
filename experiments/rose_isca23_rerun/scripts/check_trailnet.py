import sys, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, sys.argv[1]); import trailnet as T
for d in [6, 11, 14, 18, 34]:
    p = f"{sys.argv[2]}/trail_resnet{d}_complex.onnx"
    m = T.load_onnx(d, p, heads="softmax")
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    x = np.random.RandomState(d).rand(8, 3, 56, 56).astype(np.float32)
    ref = np.concatenate([s.run(None, {"input": x[i:i+1]})[0] for i in range(8)])
    out = m(torch.from_numpy(x)).detach().numpy()
    print(d, "max abs diff vs ONNX", float(np.abs(out - ref).max()))
