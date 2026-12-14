#!/usr/bin/env python3
"""
Quest 3 + ESP32 4-Finger Hand Tracking V6 — Zero-PyTorch Live Runtime
Supports:
  - Right Hand only (--hand right)
  - Left Hand only  (--hand left, auto-mirrored IR input + true anatomical Left 3D hand)
  - Dual-Hand Live  (--dual / --left_source ... --right_source ...)
  - Smart cross-platform backend auto-routing (--backend auto):
      * Apple Silicon macOS -> CoreML FP16 V6-MNV4 (0.73 ms / 1,372 FPS single, 686 FPS dual)
      * CUDA / DirectML GPU -> ONNX FP16 V6-MNV4
      * Pure CPU Dual-Hand  -> ONNX FP16 V6-MNV3 (5.30 ms / 94 FPS dual, avoids CPU FP16 tail lag)
      * Pure CPU Single-Hand -> ONNX FP32/FP16 V6-MNV4
  - P0 post-processing: C1 smoothstep splay curl-gating + temperature-calibrated sigma & confidence
  - Real-time UDP JSON streaming (curl, joints, gated splay, calibrated sigma_deg & confidence)

Quick start:
  python run_live.py --demo --hand right --loop
  python run_live.py --demo --hand left --loop
  python run_live.py --demo --dual --loop
  python run_live.py --dual --left_source http://192.168.1.101:81/stream --right_source http://192.168.1.102:81/stream --udp 127.0.0.1:9000
"""
import argparse
import importlib.util
import json
import os
import platform
import socket
import sys
import time

import cv2
import numpy as np

from quest3_hand.filtering import (
    DEFAULT_SIGMA_TAU,
    SPRING_PRESETS,
    VelocityAdaptiveSpring,
    calibrate_sigma,
    gate_splay_by_curl,
    make_spring,
    sigma_to_confidence,
)
from quest3_hand.kinematics import FINGER_COLORS, FINGER_NAMES, fk_clean4, render_hand_3d
from quest3_hand.udp_stream import UdpMjpegCapture, parse_udp_url

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(REPO_DIR, "models")
ASSETS_DIR = os.path.join(REPO_DIR, "assets")

FLIP_LABELS = {0: "NONE", 1: "H-FLIP", 2: "V-FLIP", 3: "180"}
ROT_LABELS = {0: "0d", 1: "90CW", 2: "180", 3: "90CCW"}

MODEL_FILENAMES = {
    ("mnv4", "coreml"): "quest3_hand_v6_mnv4_medium.mlpackage",
    ("mnv4", "onnx_fp16"): "quest3_hand_v6_mnv4_medium_fp16.onnx",
    ("mnv4", "onnx_fp32"): "quest3_hand_v6_mnv4_medium_fp32.onnx",
    ("mnv3", "coreml"): "quest3_hand_v6_mnv3_large.mlpackage",
    ("mnv3", "onnx_fp16"): "quest3_hand_v6_mnv3_large_fp16.onnx",
    ("mnv3", "onnx_fp32"): "quest3_hand_v6_mnv3_large_fp32.onnx",
}


def detect_variant_from_path(path: str, fallback: str = "mnv4") -> str:
    low = os.path.basename(path or "").lower()
    if "mnv3" in low:
        return "mnv3"
    if "mnv4" in low:
        return "mnv4"
    return fallback


def _onnx_gpu_providers() -> list:
    if importlib.util.find_spec("onnxruntime") is None:
        return []
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    return [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]


def resolve_backend_and_model(
    backend: str = "auto",
    variant: str = "auto",
    model_path: str = None,
    dual_mode: bool = False,
    models_dir: str = MODELS_DIR,
):
    """
    Resolve the optimal (backend, variant, model_path, route_reason) for the current host.
    Explicit user flags always take precedence; `auto` picks the Pareto-optimal route.
    """
    if model_path:
        inferred_variant = detect_variant_from_path(model_path, "mnv4" if variant == "auto" else variant)
        if backend == "auto":
            resolved_backend = "coreml" if model_path.endswith(".mlpackage") else (
                "onnx_fp32" if "fp32" in model_path.lower() else "onnx_fp16"
            )
        else:
            resolved_backend = backend
        return resolved_backend, inferred_variant, model_path, "explicit --model path"

    def mpath(var: str, bk: str) -> str:
        return os.path.join(models_dir, MODEL_FILENAMES[(var, bk)])

    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    has_coreml = is_apple_silicon and importlib.util.find_spec("coremltools") is not None
    gpu_provs = _onnx_gpu_providers()

    if backend == "auto":
        # 1. Apple Silicon -> CoreML FP16 (14.4x faster than CPU ONNX: 0.73 ms / 1,372 FPS)
        if has_coreml:
            var = "mnv4" if variant == "auto" else variant
            cand = mpath(var, "coreml")
            if os.path.exists(cand):
                return "coreml", var, cand, "Apple Silicon auto -> CoreML FP16 (0.73 ms, 1,372 FPS)"
            if var == "mnv3" and os.path.exists(mpath("mnv4", "coreml")):
                return "coreml", "mnv4", mpath("mnv4", "coreml"), "Apple Silicon auto -> CoreML FP16 MNV4"

        # 2. Discrete GPU -> ONNX FP16 MNV4 flagship
        if gpu_provs:
            var = "mnv4" if variant == "auto" else variant
            cand = mpath(var, "onnx_fp16")
            if os.path.exists(cand):
                return "onnx_fp16", var, cand, f"GPU auto ({gpu_provs[0]}) -> ONNX FP16 {var.upper()}"

        # 3. Pure CPU Dual-Hand -> ONNX FP16 MNV3 (5.30 ms/hand, 94 FPS dual, P99 6.4 ms)
        if dual_mode and variant in ("auto", "mnv3") and os.path.exists(mpath("mnv3", "onnx_fp16")):
            return (
                "onnx_fp16",
                "mnv3",
                mpath("mnv3", "onnx_fp16"),
                "Pure-CPU Dual-Hand auto -> V6-MNV3 ONNX FP16 (5.3 ms/hand, 94 FPS dual; pass --variant mnv4 to override)",
            )

        # 4. Pure CPU Single-Hand -> prefer FP32 MNV4 if bundled (faster P99 on CPU than FP16), else FP16
        var = "mnv4" if variant == "auto" else variant
        if os.path.exists(mpath(var, "onnx_fp32")):
            return "onnx_fp32", var, mpath(var, "onnx_fp32"), f"Pure-CPU auto -> ONNX FP32 {var.upper()} (lower CPU P99)"
        cand = mpath(var, "onnx_fp16")
        if os.path.exists(cand):
            return "onnx_fp16", var, cand, f"Pure-CPU auto -> ONNX FP16 {var.upper()}"
        if os.path.exists(mpath("mnv3", "onnx_fp16")):
            return "onnx_fp16", "mnv3", mpath("mnv3", "onnx_fp16"), "Fallback -> V6-MNV3 ONNX FP16"
        return "onnx_fp16", var, cand, "default fallback"

    # Explicit backend selected
    var = "mnv4" if variant == "auto" else variant
    cand = mpath(var, backend)
    if not os.path.exists(cand) and backend == "onnx_fp32" and os.path.exists(mpath(var, "onnx_fp16")):
        cand = mpath(var, "onnx_fp16")
        backend = "onnx_fp16"
    return backend, var, cand, f"explicit --backend {backend} --variant {var}"


def apply_flip_rot(img: np.ndarray, flip_mode: int, rot_mode: int) -> np.ndarray:
    out = img
    if flip_mode == 1:
        out = cv2.flip(out, 1)
    elif flip_mode == 2:
        out = cv2.flip(out, 0)
    elif flip_mode == 3:
        out = cv2.flip(out, -1)
    if rot_mode == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot_mode == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot_mode == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return out


class V6SharedBackend:
    """Loads ONE V6 ONNX or CoreML model shared cleanly across Left & Right hand channels."""

    def __init__(
        self,
        backend: str = "auto",
        model_path: str = None,
        variant: str = "auto",
        dual_mode: bool = False,
        cpu_threads: int = 2,
        cpu_only: bool = False,
    ):
        if cpu_only and backend == "auto":
            # Force CPU-only ONNX so a 99%-loaded VRChat GPU never experiences compositor hitching
            resolved_backend = "onnx_fp16"
            resolved_variant = "mnv3" if (dual_mode and variant == "auto") else ("mnv4" if variant == "auto" else variant)
            cand = os.path.join(MODELS_DIR, MODEL_FILENAMES[(resolved_variant, resolved_backend)])
            if not os.path.exists(cand):
                resolved_backend, resolved_variant, cand, reason = resolve_backend_and_model(
                    backend="onnx_fp16", variant=variant, model_path=model_path, dual_mode=dual_mode
                )
            else:
                reason = f"VR --cpu_only -> ONNX CPU {resolved_variant.upper()} ({cpu_threads} threads, 0% GPU contention)"
            resolved_path = model_path or cand
        else:
            resolved_backend, resolved_variant, resolved_path, reason = resolve_backend_and_model(
                backend=backend,
                variant=variant,
                model_path=model_path,
                dual_mode=dual_mode,
            )
        self.backend = resolved_backend
        self.variant = resolved_variant
        self.model_path = resolved_path
        self.default_sigma_tau = DEFAULT_SIGMA_TAU.get(resolved_variant, 1.60)

        if not os.path.exists(resolved_path):
            sys.exit(f"[ERROR] Model not found: {resolved_path}")

        if self.backend == "coreml":
            import coremltools as ct

            self.mlmodel = ct.models.MLModel(resolved_path)
            print(f"[V6] Loaded CoreML FP16 ({self.variant.upper()}): {resolved_path} | route={reason}")
        else:
            import onnxruntime as ort

            # VR-safe ONNX Runtime SessionOptions:
            #   - Cap intra_op threads (default 2) so VRChat / SteamVR threads are never starved
            #   - Disable thread-pool busy-spinning (`allow_spinning=0`) -> ~0% idle CPU between frames!
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass

            provs = ["CPUExecutionProvider"] if cpu_only else (_onnx_gpu_providers() + ["CPUExecutionProvider"])
            self.sess = ort.InferenceSession(resolved_path, sess_options=sess_opts, providers=provs)
            active_provs = self.sess.get_providers()
            print(
                f"[V6] Loaded ONNX ({self.variant.upper()}): {resolved_path} | "
                f"providers={active_provs} | threads={sess_opts.intra_op_num_threads} (no-spin) | route={reason}"
            )
            if (
                dual_mode
                and self.variant == "mnv4"
                and self.backend == "onnx_fp16"
                and active_provs == ["CPUExecutionProvider"]
            ):
                print(
                    "[V6 TIP] Pure-CPU Dual-Hand with MNV4 FP16 has higher P99 tail latency (~20ms). "
                    "Use --backend auto or --variant mnv3 for smooth 94 FPS dual-hand on CPU."
                )

    def infer(self, x: np.ndarray, dt_arr: np.ndarray, h_in: np.ndarray):
        if self.backend == "coreml":
            out = self.mlmodel.predict({"ir_frame": x, "dt": dt_arr, "h_in": h_in})
            return out["mu_deg"][0], out["sigma_deg"][0], out["h_out"]
        mu, sigma, _, h_out = self.sess.run(None, {"ir_frame": x, "dt": dt_arr, "h_in": h_in})
        return mu[0], sigma[0], h_out


# Backwards-compatible alias for external scripts importing V5SharedBackend
V5SharedBackend = V6SharedBackend


class HandTrackerChannel:
    """Independent tracking state (GRU hidden state, spring filter, P0 gating/calibration) for Left or Right hand."""

    def __init__(
        self,
        side: str,
        shared_backend: V6SharedBackend,
        flip_mode: int = None,
        rot_mode: int = 0,
        sigma_tau: float = None,
        splay_gate: bool = True,
        spring_preset: str = "balanced",
    ):
        assert side in ("left", "right")
        self.side = side
        self.backend = shared_backend
        # Left hand defaults to H-FLIP so a symmetrically mounted Left ESP32 maps onto canonical Right view
        self.flip_mode = (1 if side == "left" else 0) if flip_mode is None else flip_mode
        self.rot_mode = rot_mode
        self.sigma_tau = float(shared_backend.default_sigma_tau if sigma_tau is None else sigma_tau)
        self.splay_gate = bool(splay_gate)
        self.spring_preset = spring_preset
        self.h = np.zeros((2, 1, 224), dtype=np.float32)
        self.spring = make_spring(preset=spring_preset, sigma_tau_ref=self.sigma_tau)
        # Pre-allocated inference buffers (zero per-frame heap allocation)
        self._x_buf = np.empty((1, 1, 192, 256), dtype=np.float32)
        self._dt_buf = np.empty((1, 1), dtype=np.float32)

    def reset(self):
        self.h.fill(0.0)
        self.spring.reset()

    def orient_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        return apply_flip_rot(frame_bgr, self.flip_mode, self.rot_mode)

    def step(self, frame_bgr: np.ndarray, dt: float = 1.0 / 30.0, smooth_on: bool = True, splay_gate: bool = None):
        model_frame = self.orient_frame(frame_bgr)
        gray = cv2.cvtColor(model_frame, cv2.COLOR_BGR2GRAY) if model_frame.ndim == 3 else model_frame
        if gray.shape != (192, 256):
            gray = cv2.resize(gray, (256, 192), interpolation=cv2.INTER_AREA)
        np.multiply(gray, np.float32(1.0 / 255.0), out=self._x_buf[0, 0], casting="unsafe")
        self._dt_buf[0, 0] = float(np.clip(dt, 0.005, 0.25))

        t0 = time.perf_counter()
        mu_raw, sig_raw, self.h = self.backend.infer(self._x_buf, self._dt_buf, self.h)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # P0-1: Temperature-scaled uncertainty calibration (ECE 1.68 -> 0.38 deg)
        sig_cal = calibrate_sigma(sig_raw, tau=self.sigma_tau)

        # P0-2: Pre-spring C1 smoothstep splay curl-gating (cuts fist gimbal-lock jitter 35-43%)
        mu_in = mu_raw.astype(np.float32, copy=True)
        use_gate = self.splay_gate if splay_gate is None else bool(splay_gate)
        if use_gate:
            mu_in[16:19] = gate_splay_by_curl(mu_in[16:19], mu_in[0:4])

        mu = self.spring.step(mu_in, sig_cal, dt=dt) if smooth_on else mu_in
        curl_deg = mu[0:4]
        joint_deg = mu[4:16]
        splay_deg = mu[16:19]
        sigma_curl_deg = sig_cal[0:4]
        confidence = sigma_to_confidence(sigma_curl_deg)
        curl01 = np.clip((curl_deg + 5.0) / 65.0, 0.0, 1.0)
        return model_frame, curl01, curl_deg, joint_deg, splay_deg, sigma_curl_deg, confidence, infer_ms


def draw_hand_row(
    tracker: HandTrackerChannel,
    model_frame: np.ndarray,
    curl01: np.ndarray,
    curl_deg: np.ndarray,
    joint_deg: np.ndarray,
    splay_deg: np.ndarray,
    sigma_deg: np.ndarray,
    confidence: np.ndarray,
    infer_ms: float,
    smooth_on: bool,
    splay_gate: bool,
    h: int = 340,
) -> np.ndarray:
    ir_w, sk_w, pn_w = 280, 340, 340
    vis_frame = cv2.cvtColor(model_frame, cv2.COLOR_GRAY2BGR) if model_frame.ndim == 2 else model_frame
    ir_p = cv2.resize(vis_frame, (ir_w, h))
    cv2.rectangle(ir_p, (0, 0), (ir_w, 34), (16, 20, 26), -1)
    side_u = tracker.side.upper()
    cv2.putText(
        ir_p,
        f"{side_u} IR [{FLIP_LABELS[tracker.flip_mode]}/{ROT_LABELS[tracker.rot_mode]}]",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    pts = fk_clean4(curl_deg, joint_deg, splay_deg, side=tracker.side)
    skel_p = render_hand_3d(pts, side=tracker.side, w=sk_w, h=h)

    pnl = np.full((h, pn_w, 3), 22, dtype=np.uint8)
    fps = 1000.0 / max(infer_ms, 0.05)
    mean_conf = float(np.mean(confidence) * 100.0)
    mean_sig = float(np.mean(sigma_deg))
    cv2.putText(
        pnl,
        f"{side_u} | {infer_ms:.2f}ms ({fps:.0f} FPS) | Conf {mean_conf:.0f}%",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (110, 245, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        pnl,
        f"Smooth:{'ON' if smooth_on else 'OFF'} Gate:{'ON' if splay_gate else 'OFF'} sig:{mean_sig:.1f}d | [l/r][t][s][g][q]",
        (8, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (165, 185, 200),
        1,
        cv2.LINE_AA,
    )
    bx0, bw = 64, 174
    ja4 = joint_deg.reshape(4, 3)
    for fi, fn in enumerate(FINGER_NAMES):
        y = 58 + fi * 68
        col = FINGER_COLORS[fi]
        cv2.putText(pnl, fn, (10, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        cv2.rectangle(pnl, (bx0, y + 2), (bx0 + bw, y + 18), (48, 52, 60), -1)
        cv2.rectangle(pnl, (bx0, y + 2), (bx0 + int(float(curl01[fi]) * bw), y + 18), col, -1)
        cv2.putText(
            pnl,
            f"{curl01[fi]:.2f} ({curl_deg[fi]:+3.0f}d)",
            (bx0 + bw + 5, y + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (225, 235, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            pnl,
            f"MCP:{ja4[fi, 0]:+3.0f}d PIP:{ja4[fi, 1]:+3.0f}d DIP:{ja4[fi, 2]:+3.0f}d | s:{sigma_deg[fi]:.1f}d",
            (10, y + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (155, 170, 185),
            1,
            cv2.LINE_AA,
        )
    return np.hstack([ir_p, skel_p, pnl])


def open_source(src):
    if isinstance(src, str) and src.lower().startswith("udp://"):
        host, port = parse_udp_url(src)
        cap = UdpMjpegCapture(host=host, port=port, grayscale=True)
        print(f"[V6] Listening for ESP32 Q3HT UDP MJPEG stream on udp://{host}:{port}")
        return cap, False, True
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Failed to open video source: {src}")
    # Minimize OpenCV internal capture queue for live webcams / HTTP MJPEG streams
    if not (isinstance(src, str) and os.path.isfile(src)):
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    is_file = isinstance(src, str) and os.path.isfile(src)
    return cap, is_file, False


def main():
    parser = argparse.ArgumentParser(description="Quest 3 + ESP32 Hand Tracking V6 Live (Left / Right / Dual)")
    parser.add_argument("--hand", choices=["right", "left"], default="right", help="Single-hand mode side")
    parser.add_argument("--dual", action="store_true", help="Run BOTH Left and Right hands simultaneously")
    parser.add_argument("--source", default=None, help="Single-hand source (udp://:9010, http://.../stream, webcam index, or video)")
    parser.add_argument("--left_source", default=None, help="Left-hand source for dual mode (e.g. udp://:9010)")
    parser.add_argument("--right_source", default=None, help="Right-hand source for dual mode (e.g. udp://:9011)")
    parser.add_argument("--left_flip", type=int, default=None, help="Left flip override: 0=none, 1=hflip(default), 2=vflip, 3=180")
    parser.add_argument("--right_flip", type=int, default=None, help="Right flip override: 0=none(default), 1=hflip, 2=vflip, 3=180")
    parser.add_argument("--demo", action="store_true", help="Use built-in 5-second ESP32 sample clip")
    parser.add_argument("--backend", choices=["auto", "onnx_fp16", "onnx_fp32", "coreml"], default="auto")
    parser.add_argument("--variant", choices=["auto", "mnv4", "mnv3"], default="auto", help="Model variant (auto picks MNV4 on CoreML/GPU, MNV3 on dual CPU)")
    parser.add_argument("--model", default=None, help="Optional custom ONNX/CoreML model path")
    parser.add_argument("--cpu_only", action="store_true", help="Pin ONNX inference to CPU (0%% GPU contention while playing VRChat!)")
    parser.add_argument("--threads", type=int, default=2, help="ONNX CPU intra-op thread cap (default: 2, keeps CPU free for VRChat)")
    parser.add_argument(
        "--spring_preset",
        choices=list(SPRING_PRESETS.keys()),
        default="balanced",
        help="Velocity-adaptive spring preset: balanced (55ms lag, best MAE), ultra_low (30ms lag), default (80ms), cinematic (90ms)",
    )
    parser.add_argument("--vr_mode", action="store_true", help="VR gaming shortcut: --headless --max_fps 45 --threads 2 --udp 127.0.0.1:9001")
    parser.add_argument("--max_fps", type=float, default=0.0, help="Optional FPS cap to limit CPU usage (0=uncapped; --vr_mode sets 45)")
    parser.add_argument("--udp", default=None, help="Optional UDP host:port (e.g. 127.0.0.1:9001; reserve 9000 for VRChat OSC)")
    parser.add_argument("--no_smooth", action="store_true", help="Disable velocity-adaptive spring filter")
    parser.add_argument("--no_splay_gate", action="store_true", help="Disable high-curl splay gimbal-lock gating")
    parser.add_argument("--sigma_tau", type=float, default=None, help="Override uncertainty temperature scaling factor (default: 1.60 MNV4 / 1.90 MNV3)")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window (recommended during VR gaming)")
    parser.add_argument("--loop", action="store_true", help="Loop video files continuously")
    parser.add_argument("--max_frames", type=int, default=0, help="Stop cleanly after N frames (0=run forever)")
    parser.add_argument("--save_preview", default=None, help="Optional path to save one rendered UI frame JPG")
    args = parser.parse_args()

    if args.vr_mode:
        args.headless = True
        if args.max_fps <= 0.0:
            args.max_fps = 45.0
        if args.udp is None:
            args.udp = "127.0.0.1:9001"

    demo_mp4 = os.path.join(ASSETS_DIR, "sample_e1_5s.mp4")
    dual_mode = args.dual or (args.left_source is not None and args.right_source is not None)
    shared = V6SharedBackend(
        backend=args.backend,
        model_path=args.model,
        variant=args.variant,
        dual_mode=dual_mode,
        cpu_threads=args.threads,
        cpu_only=args.cpu_only,
    )

    splay_gate_on = not args.no_splay_gate
    channels = []
    if dual_mode:
        l_src = demo_mp4 if (args.demo or args.left_source is None) else args.left_source
        r_src = demo_mp4 if (args.demo or args.right_source is None) else args.right_source
        sim_left_demo = bool(l_src == demo_mp4)
        cap_l, is_file_l, is_udp_l = open_source(l_src)
        cap_r, is_file_r, is_udp_r = open_source(r_src)
        channels.append((
            HandTrackerChannel(
                "left", shared, flip_mode=args.left_flip, sigma_tau=args.sigma_tau,
                splay_gate=splay_gate_on, spring_preset=args.spring_preset,
            ),
            cap_l, is_file_l, is_udp_l, sim_left_demo,
        ))
        channels.append((
            HandTrackerChannel(
                "right", shared, flip_mode=args.right_flip, sigma_tau=args.sigma_tau,
                splay_gate=splay_gate_on, spring_preset=args.spring_preset,
            ),
            cap_r, is_file_r, is_udp_r, False,
        ))
    else:
        src = demo_mp4 if (args.demo or args.source is None) else args.source
        cap, is_file, is_udp = open_source(src)
        side = args.hand
        sim_left = bool(src == demo_mp4 and side == "left")
        flip_ov = args.left_flip if side == "left" else args.right_flip
        channels.append((
            HandTrackerChannel(
                side, shared, flip_mode=flip_ov, sigma_tau=args.sigma_tau,
                splay_gate=splay_gate_on, spring_preset=args.spring_preset,
            ),
            cap, is_file, is_udp, sim_left,
        ))

    udp_sock, udp_addr = None, None
    if args.udp:
        h_s, p_s = args.udp.rsplit(":", 1)
        udp_addr = (h_s, int(p_s))
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(
            f"[V6] Streaming live JSON poses (spring={args.spring_preset}, max_fps={args.max_fps or 'uncapped'}) "
            f"over UDP -> {udp_addr}"
        )

    smooth_on = not args.no_smooth
    min_frame_dt = (1.0 / args.max_fps) if args.max_fps > 0.0 else 0.0
    t_prev_side = {tr.side: time.perf_counter() for tr, *_ in channels}
    t_last_log = time.perf_counter()
    n_frames, n_inferences, ms_sum = 0, 0, 0.0
    saved_preview = False

    try:
        while True:
            t_loop_start = time.perf_counter()

            rows = []
            payload = {"ts": round(time.time(), 4)}
            any_file = False
            any_updated = False
            done = False

            for tracker, cap, is_file, is_udp, sim_left_raw in channels:
                any_file = any_file or is_file
                if is_udp:
                    # Wait briefly only on the first unread channel; poll subsequent channels non-blocking
                    wait_t = 0.0 if any_updated else (0.012 if dual_mode else 0.05)
                    ok, raw = cap.read(timeout=wait_t)
                    if not ok:
                        continue
                else:
                    ok, raw = cap.read()
                    if not ok:
                        if is_file and args.loop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            tracker.reset()
                            ok, raw = cap.read()
                        if not ok:
                            done = True
                            break

                if sim_left_raw:
                    raw = cv2.flip(raw, 1)

                now_s = time.perf_counter()
                dt_real = now_s - t_prev_side[tracker.side]
                t_prev_side[tracker.side] = now_s
                dt = (1.0 / 30.0) if is_file else dt_real

                model_fr, curl01, curl_deg, joint_deg, splay_deg, sigma_deg, confidence, infer_ms = tracker.step(
                    raw, dt=dt, smooth_on=smooth_on, splay_gate=splay_gate_on
                )
                ms_sum += infer_ms
                n_inferences += 1
                any_updated = True

                hand_pkt = {
                    "curl01": [round(float(v), 4) for v in curl01],
                    "curl_deg": [round(float(v), 2) for v in curl_deg],
                    "joint_deg": [round(float(v), 1) for v in joint_deg],
                    "splay_deg": [round(float(v), 1) for v in splay_deg],
                    "sigma_deg": [round(float(v), 2) for v in sigma_deg],
                    "confidence": [round(float(v), 3) for v in confidence],
                    "infer_ms": round(infer_ms, 2),
                }
                if dual_mode:
                    payload[tracker.side] = hand_pkt
                else:
                    payload["hand"] = tracker.side
                    payload.update(hand_pkt)

                if (not args.headless) or (args.save_preview and not saved_preview and n_frames == 25):
                    rows.append(
                        draw_hand_row(
                            tracker, model_fr, curl01, curl_deg, joint_deg, splay_deg,
                            sigma_deg, confidence, infer_ms, smooth_on, splay_gate_on, h=340,
                        )
                    )

            if done:
                break

            if not any_updated:
                # Idle sleep when waiting for ESP32 UDP packets -> ~0% CPU!
                time.sleep(0.005)
                if time.perf_counter() - t_last_log >= 5.0:
                    t_last_log = time.perf_counter()
                    print("[V6] Waiting for incoming ESP32 UDP frames...")
                continue

            n_frames += 1

            if udp_sock:
                udp_sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), udp_addr)

            if rows:
                canvas = np.vstack(rows)
                if args.save_preview and not saved_preview and n_frames >= 25:
                    cv2.imwrite(args.save_preview, canvas)
                    saved_preview = True
                if not args.headless:
                    win_name = (
                        "Quest 3 + ESP32 Hand Tracking V6 (Dual-Hand Live)"
                        if dual_mode
                        else f"Quest 3 + ESP32 Hand Tracking V6 ({channels[0][0].side.upper()} Live)"
                    )
                    cv2.imshow(win_name, canvas)
                    key = cv2.waitKey(1 if not any_file else 15) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    elif key == ord(" "):
                        for tr, *_ in channels:
                            tr.reset()
                    elif key == ord("s"):
                        smooth_on = not smooth_on
                    elif key == ord("g"):
                        splay_gate_on = not splay_gate_on
                    elif key == ord("l") or (key == ord("f") and channels[0][0].side == "left"):
                        for tr, *_ in channels:
                            if tr.side == "left":
                                tr.flip_mode = (tr.flip_mode + 1) % 4
                    elif key == ord("r") or (key == ord("f") and channels[0][0].side == "right"):
                        for tr, *_ in channels:
                            if tr.side == "right":
                                tr.flip_mode = (tr.flip_mode + 1) % 4
                    elif key == ord("t"):
                        for tr, *_ in channels:
                            tr.rot_mode = (tr.rot_mode + 1) % 4
            elif args.headless and (time.perf_counter() - t_last_log >= 5.0):
                t_last_log = time.perf_counter()
                avg_ms = ms_sum / max(n_inferences, 1)
                print(f"[V6 VR-HEADLESS] frames={n_frames} | avg_infer={avg_ms:.2f} ms/hand | preset={args.spring_preset}")

            if args.max_frames > 0 and n_frames >= args.max_frames:
                break

            if min_frame_dt > 0.0:
                rem = min_frame_dt - (time.perf_counter() - t_loop_start)
                if rem > 0.001:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        for _, cap, *_ in channels:
            cap.release()
        if udp_sock:
            udp_sock.close()
        if not args.headless:
            cv2.destroyAllWindows()
        if n_inferences > 0:
            avg_ms = ms_sum / n_inferences
            mode_tag = "DUAL" if dual_mode else channels[0][0].side.upper()
            print(
                f"[V6 {mode_tag}] Processed {n_frames} ticks ({n_inferences} hand inferences) | "
                f"Avg per-hand inference: {avg_ms:.2f} ms ({1000.0 / avg_ms:.0f} FPS)"
            )


if __name__ == "__main__":
    main()
