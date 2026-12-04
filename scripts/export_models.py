#!/usr/bin/env python3
"""
Export a trained Quest3HandV5Net PyTorch checkpoint to:
  - ONNX FP32 & FP16 (cross-platform CPU / CUDA)
  - Apple CoreML FP16 (.mlpackage, macOS / Apple Silicon)
and verify numerical parity + inference latency.
"""
import argparse
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16 as onnx_fp16

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from quest3_hand.model import Quest3HandV5Net, V5CoreMLStaticBatch1Wrapper, V5StepWrapper


def bench_onnx(path: str, x0: np.ndarray, dt0: np.ndarray, h0: np.ndarray, ref_mu: np.ndarray):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = {"ir_frame": x0, "dt": dt0, "h_in": h0}
    mu, _, _, _ = sess.run(None, inp)
    d_mu = float(np.max(np.abs(mu - ref_mu)))
    for _ in range(15):
        sess.run(None, inp)
    t0 = time.perf_counter()
    for _ in range(120):
        sess.run(None, inp)
    ms = (time.perf_counter() - t0) / 120.0 * 1000.0
    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"  {os.path.basename(path):38s} | {sz:5.2f} MB | {ms:5.2f} ms ({1000.0/ms:5.0f} FPS) | max_diff={d_mu:.2e}")


def main():
    parser = argparse.ArgumentParser(description="Export Quest3HandV5Net to ONNX & CoreML")
    parser.add_argument("--ckpt", required=True, help="Path to trained .pt checkpoint")
    parser.add_argument("--backbone", default=None, help="Override backbone name (default: read from checkpoint)")
    parser.add_argument("--out_dir", default="models", help="Output directory")
    parser.add_argument("--tag", default="v6_mnv4_medium", help="Output filename stem tag")
    parser.add_argument("--skip_coreml", action="store_true", help="Skip Apple CoreML export")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    bb = args.backbone or ckpt.get("backbone", "mobilenetv4_conv_medium.e500_r256_in1k")

    model = Quest3HandV5Net(backbone=bb, pretrained=False).eval()
    model.load_state_dict(ckpt["state_dict"])
    wrapper = V5StepWrapper(model).eval()

    x0 = torch.rand(1, 1, 192, 256, dtype=torch.float32)
    dt0 = torch.tensor([[1.0 / 30.0]], dtype=torch.float32)
    h0 = torch.zeros(2, 1, 224, dtype=torch.float32)
    with torch.no_grad():
        ref_mu, _, _, _ = wrapper(x0, dt0, h0)
    ref_mu_np = ref_mu.numpy()

    fp32_p = os.path.join(args.out_dir, f"quest3_hand_{args.tag}_fp32.onnx")
    torch.onnx.export(
        wrapper,
        (x0, dt0, h0),
        fp32_p,
        input_names=["ir_frame", "dt", "h_in"],
        output_names=["mu_deg", "sigma_deg", "pinch9", "h_out"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(fp32_p))
    bench_onnx(fp32_p, x0.numpy(), dt0.numpy(), h0.numpy(), ref_mu_np)

    fp16_p = os.path.join(args.out_dir, f"quest3_hand_{args.tag}_fp16.onnx")
    m32 = onnx.load(fp32_p)
    block = [n.name for n in m32.graph.node if "finger_interact" in n.name]
    onnx.save(
        onnx_fp16.convert_float_to_float16(
            m32, keep_io_types=True, node_block_list=block, min_positive_val=1e-7, max_finite_val=1e4
        ),
        fp16_p,
    )
    bench_onnx(fp16_p, x0.numpy(), dt0.numpy(), h0.numpy(), ref_mu_np)

    if not args.skip_coreml:
        import coremltools as ct

        cm_p = os.path.join(args.out_dir, f"quest3_hand_{args.tag}.mlpackage")
        cm_wrap = V5CoreMLStaticBatch1Wrapper(model).eval()
        traced = torch.jit.trace(cm_wrap, (x0, dt0, h0), check_trace=False)
        mlm = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="ir_frame", shape=x0.shape),
                ct.TensorType(name="dt", shape=dt0.shape),
                ct.TensorType(name="h_in", shape=h0.shape),
            ],
            outputs=[
                ct.TensorType(name="mu_deg"),
                ct.TensorType(name="sigma_deg"),
                ct.TensorType(name="pinch9"),
                ct.TensorType(name="h_out"),
            ],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS14,
        )
        mlm.save(cm_p)
        cm_in = {"ir_frame": x0.numpy(), "dt": dt0.numpy(), "h_in": h0.numpy()}
        cm_out = mlm.predict(cm_in)
        d_cm = float(np.max(np.abs(cm_out["mu_deg"] - ref_mu_np)))
        print(f"  {os.path.basename(cm_p):38s} | exported CoreML FP16 | max_diff={d_cm:.2e}")


if __name__ == "__main__":
    main()
