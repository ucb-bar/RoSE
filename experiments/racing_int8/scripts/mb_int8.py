"""ModelBlaster int8 extraction + a batched executor of the written IR for accuracy studies.

extract_ir()  ModelBlaster's own extract(quant="int8") (the racing_mb clone), with
              int8_fast.patch() so the golden simulation is fast (same integers).
run_ir()      batched execution of graph.json/weights.npz with the golden's semantics,
              covering the ops these two networks lower to (conv2d_s8[_pc], linear_s8[_pc],
              relu/relu6, add_s8, cat*_c1_s8, upsample_nearest_s8, view, fp16 islands).
check_golden() run_ir on io.npz's input == io.npz's output (byte-identical) or raise.
"""
from __future__ import annotations

import json
import os
import sys

MB_PARENT = os.environ.get("RACING_MB_PARENT", "/scratch/dima/racing_mb")
if MB_PARENT not in sys.path:
    sys.path.insert(0, MB_PARENT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import int8_fast as F  # noqa: E402
from modelblaster.pipeline.extract_graph import (  # noqa: E402
    _requantize_int, _requantize_int_per_oc, _round_half_away)


def extract_ir(model, sample, calib, out_dir, per_channel=False, per_channel_depthwise=True,
               clamp_aware=True, policy="max", fp16_op_names=None, input_max_abs=None, cat_shared=False):
    os.environ["MB_INT8_CLAMP_AWARE_RANGES"] = "1" if clamp_aware else "0"
    os.environ["MB_INT8_CAT_SHARED_SCALE"] = "1" if cat_shared else "0"
    os.environ["MB_INT8_CALIB_POLICY"] = policy
    if input_max_abs:
        os.environ["MB_INPUT_MAX_ABS"] = str(input_max_abs)
    else:
        os.environ.pop("MB_INPUT_MAX_ABS", None)
    from modelblaster.pipeline.extract_graph import extract
    F.patch()
    return extract(model, sample, name=os.path.basename(out_dir.rstrip("/")), out_dir=out_dir, quant="int8",
                   calibration_samples=calib, per_channel=per_channel,
                   per_channel_depthwise=per_channel_depthwise, fp16_op_names=fp16_op_names)


def load_ir(d):
    ir = json.load(open(os.path.join(d, "graph.json")))
    W = dict(np.load(os.path.join(d, "weights.npz")))
    return ir, W


def _golden_c_float():
    return os.environ.get("MB_INT8_GOLDEN_C_FLOAT", "0") == "1"


def _rnd(f):
    return (_round_half_away(np.asarray(f).astype(np.float64)) if _golden_c_float() else np.round(f))


def run_ir(ir, W, inputs, keep_all=False):
    """inputs: list of batched arrays (N, ...) in each graph input's surface dtype
    (int8 for i8 inputs). Returns list of outputs (N, ...)."""
    in_names = ir["input"].get("tensors") or [ir["input"]["tensor"]]
    act = dict(zip(in_names, inputs))
    N = inputs[0].shape[0]
    tm = ir.get("tensors", {})
    for op in ir["ops"]:
        k, o = op["op"], op["outputs"][0]
        a0 = act[op["inputs"][0]]
        sh = op.get("shape", {})
        q = op.get("quant", {})
        if k == "conv2d_s8":
            act[o] = F.conv2d_s8(F._shape4(a0, sh, ("IC", "IH", "IW")), sh, q, W[op["weight"]], W[op["bias"]])
        elif k == "conv2d_s8_pc":
            act[o] = F.conv2d_s8_pc(F._shape4(a0, sh, ("IC", "IH", "IW")), sh, q, W[op["weight"]], W[op["bias"]],
                                    W[q["output_multiplier_per_oc_key"]], W[q["output_shift_per_oc_key"]])
        elif k == "depthwise_conv2d_s8":
            C = int(sh.get("groups", sh["OC"]))
            act[o] = F.depthwise_conv2d_s8(a0.reshape(N, C, sh["IH"], sh["IW"]), sh, q, W[op["weight"]], W[op["bias"]])
        elif k == "depthwise_conv2d_s8_pc":
            C = int(sh.get("groups", sh["OC"]))
            act[o] = F.depthwise_conv2d_s8_pc(a0.reshape(N, C, sh["IH"], sh["IW"]), sh, q, W[op["weight"]],
                                              W[op["bias"]], W[q["output_multiplier_per_oc_key"]],
                                              W[q["output_shift_per_oc_key"]])
        elif k in ("linear_s8", "linear_s8_pc"):
            M1 = sh["M"]  # rows per sample
            x = a0.reshape(N * M1, sh["K"]).astype(np.int64)
            w = W[op["weight"]].reshape(sh["N"], sh["K"]).astype(np.int64)
            b = W[op["bias"]].astype(np.int64)
            if k == "linear_s8":
                acc = (x + q["input_offset"]) @ (w + q["filter_offset"]).T + b
                v = _requantize_int(acc.astype(np.int32), q["output_multiplier"], q["output_shift"]) + q["output_offset"]
            else:
                acc = x @ w.T + b
                v = _requantize_int_per_oc(acc.astype(np.int32), W[q["output_multiplier_per_oc_key"]],
                                           W[q["output_shift_per_oc_key"]], oc_axis=1)
            act[o] = np.clip(v, q["activation_min"], q["activation_max"]).astype(np.int8).reshape(N, M1 * sh["N"])
        elif k == "relu_s8":
            act[o] = np.maximum(a0, 0).astype(np.int8)
        elif k == "relu6_s8":
            act[o] = np.clip(a0, 0, op["clamp_max"]).astype(np.int8)
        elif k == "add_s8":
            a = act[op["inputs"][0]].astype(np.float32) * np.float32(q["scale_a"])
            b = act[op["inputs"][1]].astype(np.float32) * np.float32(q["scale_b"])
            if a.shape != b.shape:
                a, b = a.reshape(N, -1), b.reshape(N, -1)
            v = _rnd((a + b) / np.float32(q["scale_out"])).astype(np.int32)
            act[o] = np.clip(v, q["activation_min"], q["activation_max"]).astype(np.int8)
        elif k == "upsample_nearest_s8":
            s = sh["scale"]
            t = F._shape4(a0, sh, ("C", "IH", "IW"))
            act[o] = np.repeat(np.repeat(t, s, axis=2), s, axis=3)
        elif k in ("cat2_c1_s8_copy", "cat3_c1_s8_copy", "cat4_c1_s8_copy"):
            H_, W_ = sh.get("H", 1), sh.get("W", 1)
            act[o] = np.concatenate([act[nm].reshape(N, c, H_, W_) for nm, c in zip(op["inputs"], sh["C_inputs"])],
                                    axis=1).astype(np.int8)
        elif k in ("cat2_c1_s8", "cat3_c1_s8", "cat4_c1_s8"):
            parts = []
            H_, W_ = sh.get("H", 1), sh.get("W", 1)
            for nm, s_in, c in zip(op["inputs"], q["scales_in"], sh["C_inputs"]):
                t = act[nm].reshape(N, c, H_, W_).astype(np.float32) * np.float32(s_in)
                v = np.clip(np.round(t / np.float32(q["scale_out"])).astype(np.int32),
                            q["activation_min"], q["activation_max"])
                parts.append(v.astype(np.int8))
            act[o] = np.concatenate(parts, axis=1)
        elif k == "view":
            act[o] = a0.reshape(N, -1)
        elif k == "cast_i8_to_f16":
            act[o] = (a0.astype(np.float32) * np.float32(q["scale"])).astype(np.float16)
        elif k == "cast_f16_to_i8":
            v = np.round(a0.astype(np.float32) / np.float32(q["scale"]))
            act[o] = np.clip(v, -128, 127).astype(np.int8)
        elif k == "linear_f16":
            x = a0.reshape(N * sh["M"], sh["K"]).astype(np.float32)
            w = W[op["weight"]].reshape(sh["N"], sh["K"]).astype(np.float32)
            y = x @ w.T + W[op["bias"]].astype(np.float32)
            act[o] = y.astype(np.float16).reshape(N, -1)
        elif k == "relu_f16":
            act[o] = np.maximum(a0, 0).astype(np.float16)
        else:
            raise NotImplementedError(f"run_ir: op {k!r}")
    outs = ir["output"].get("tensors") or [ir["output"]["tensor"]]
    res = [act[x] for x in outs]
    return (res, act) if keep_all else res


def check_golden(d):
    """Batch-of-1 run_ir on io.npz inputs must equal io.npz output byte for byte."""
    ir, W = load_ir(d)
    io = np.load(os.path.join(d, "io.npz"))
    in_names = ir["input"].get("tensors") or [ir["input"]["tensor"]]
    ins = []
    for i, nm in enumerate(in_names):
        shp = ir["tensors"][nm]["shape"] if "tensors" in ir and nm in ir["tensors"] else None
        arr = io[f"input{i}"] if len(in_names) > 1 else io["input"]
        ins.append(arr.reshape([1] + list(shp[1:])) if shp else arr.reshape(1, -1))
    out = run_ir(ir, W, ins)
    got = np.concatenate([o.reshape(-1).astype(np.float64) for o in out])
    ref = io["output"].reshape(-1).astype(np.float64)
    diff = np.abs(got - ref).max()
    if diff != 0:
        raise AssertionError(f"run_ir != golden in {d}: max abs {diff}")
    return int(ref.size)


def out_scales(ir):
    outs = ir["output"].get("tensors") or [ir["output"]["tensor"]]
    return [ir["tensors"][o]["quant"]["scale"] if ir["tensors"][o].get("quant") else None for o in outs]
