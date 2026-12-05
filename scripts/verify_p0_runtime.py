#!/usr/bin/env python3
"""
Fast self-contained verification test suite for V6 P0 runtime upgrades:
  1. Uncertainty Temperature Scaling & confidence mapping
  2. C1 smoothstep splay curl-gating (open-hand invariance + curled-fist attenuation)
  3. VelocityAdaptiveSpring calibrated-sigma equivalence & stability
  4. Cross-platform auto-routing matrix (macOS CoreML vs Linux pure-CPU Dual/Single)
  5. Live demo headless smoke test (Left/Right parity = 0.000000 deg)
"""
import os
import sys

import cv2
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import run_live
from quest3_hand.filtering import (
    DEFAULT_SIGMA_TAU,
    VelocityAdaptiveSpring,
    calibrate_sigma,
    gate_splay_by_curl,
    sigma_to_confidence,
)


def test_calibration_and_confidence():
    raw = np.array([1.0, 2.5, 5.0, 10.0], dtype=np.float32)
    cal = calibrate_sigma(raw, tau=DEFAULT_SIGMA_TAU["mnv4"])
    np.testing.assert_allclose(cal, np.array([1.6, 4.0, 8.0, 16.0], dtype=np.float32), atol=1e-5)
    conf = sigma_to_confidence(cal, ref_deg=8.0)
    assert np.all((conf > 0.0) & (conf <= 1.0))
    assert np.all(np.diff(conf) < 0.0), "Confidence must strictly decrease with sigma"
    assert abs(float(conf[2]) - 0.5) < 1e-5, "sigma == ref_deg should map to 0.50 confidence"
    print("  [PASS] Uncertainty Temperature Scaling & confidence mapping")


def test_splay_curl_gating():
    splay = np.array([15.0, -10.0, 20.0], dtype=np.float32)
    # Fully open hand (<28 deg) -> 100% preserved
    open_curl = np.array([0.0, 5.0, 10.0, 12.0], dtype=np.float32)
    np.testing.assert_allclose(gate_splay_by_curl(splay, open_curl), splay, atol=1e-5)
    # Fully clenched fist (>=60 deg) -> attenuated to 0.15 floor
    fist_curl = np.array([65.0, 68.0, 70.0, 62.0], dtype=np.float32)
    np.testing.assert_allclose(gate_splay_by_curl(splay, fist_curl), splay * 0.15, atol=1e-5)
    # Mid-curl (44 deg = midpoint) -> exact 0.575 smoothstep midpoint
    mid_curl = np.array([44.0, 44.0, 44.0, 44.0], dtype=np.float32)
    np.testing.assert_allclose(gate_splay_by_curl(splay, mid_curl), splay * 0.575, atol=1e-5)
    print("  [PASS] C1 smoothstep splay curl-gating (open=1.0x, mid=0.575x, fist=0.15x)")


def test_spring_calibrated_equivalence():
    rng = np.random.default_rng(42)
    targets = rng.normal(25.0, 10.0, size=(60, 19)).astype(np.float32)
    sig_raw = rng.uniform(1.5, 5.0, size=(60, 19)).astype(np.float32)  # below 12 deg calibrated thr
    sig_cal = calibrate_sigma(sig_raw, tau=1.60)
    sp_raw = VelocityAdaptiveSpring(sigma_tau_ref=1.0)
    sp_cal = VelocityAdaptiveSpring(sigma_tau_ref=1.60)
    for i in range(60):
        y0 = sp_raw.step(targets[i], sig_raw[i], dt=1.0 / 30.0)
        y1 = sp_cal.step(targets[i], sig_cal[i], dt=1.0 / 30.0)
        np.testing.assert_allclose(y0, y1, atol=1e-5)
    print("  [PASS] VelocityAdaptiveSpring calibrated-sigma exact equivalence")


def test_cross_platform_routing():
    orig_plat, orig_gpu = run_live.sys.platform, run_live._onnx_gpu_providers
    run_live.sys.platform = "linux"
    run_live._onnx_gpu_providers = lambda: []
    try:
        bk_d, var_d, p_d, _ = run_live.resolve_backend_and_model("auto", "auto", None, dual_mode=True)
        bk_s, var_s, p_s, _ = run_live.resolve_backend_and_model("auto", "auto", None, dual_mode=False)
        assert bk_d == "onnx_fp16" and var_d == "mnv3" and os.path.exists(p_d)
        assert var_s == "mnv4" and os.path.exists(p_s)
    finally:
        run_live.sys.platform = orig_plat
        run_live._onnx_gpu_providers = orig_gpu
    print("  [PASS] Cross-platform auto-routing (CPU Dual -> MNV3, CPU Single -> MNV4)")


def test_live_left_right_parity():
    shared = run_live.V6SharedBackend(backend="auto", dual_mode=True)
    ch_l = run_live.HandTrackerChannel("left", shared)
    ch_r = run_live.HandTrackerChannel("right", shared)
    cap = cv2.VideoCapture(os.path.join(REPO_DIR, "assets", "sample_e1_5s.mp4"))
    max_diff = 0.0
    for _ in range(15):
        ok, fr = cap.read()
        assert ok
        _, _, c_r, j_r, s_r, sig_r, conf_r, _ = ch_r.step(fr)
        _, _, c_l, j_l, s_l, sig_l, conf_l, _ = ch_l.step(cv2.flip(fr, 1))
        max_diff = max(
            max_diff,
            float(np.max(np.abs(c_r - c_l))),
            float(np.max(np.abs(j_r - j_l))),
            float(np.max(np.abs(s_r - s_l))),
            float(np.max(np.abs(sig_r - sig_l))),
            float(np.max(np.abs(conf_r - conf_l))),
        )
    cap.release()
    assert max_diff < 1e-5, f"Left/Right mirror parity drift: {max_diff}"
    print(f"  [PASS] Live Left/Right mirror parity ({max_diff:.6f} deg across curl/joints/splay/sigma/conf)")


if __name__ == "__main__":
    print("=== Running V6 P0 Runtime Verification Suite ===")
    test_calibration_and_confidence()
    test_splay_curl_gating()
    test_spring_calibrated_equivalence()
    test_cross_platform_routing()
    test_live_left_right_parity()
    print("ALL 5 P0 RUNTIME TESTS PASSED!")
