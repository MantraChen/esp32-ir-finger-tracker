#!/usr/bin/env python3
"""
Mock ESP32-S3-Zero Q3HT UDP MJPEG Streamer (Dual-Hand Hardware-Free Test Utility)
=================================================================================
Encodes grayscale QVGA JPEG frames from a sample video and blasts them over the EXACT
16-byte `Q3HT` chunked-UDP wire protocol used by `firmware/esp32_s3_zero_uvc`!

Use this to test the full `ESP32 -> run_live.py (udp://) -> vrc_bridge.py -> VRChat/Dashboard`
pipeline end-to-end before hardware arrives (or for CI / performance benchmarking).
"""
import argparse
import os
import socket
import sys
import time

import cv2

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from quest3_hand.udp_stream import pack_jpeg_to_q3ht


def main():
    parser = argparse.ArgumentParser(description="Mock ESP32 Q3HT UDP MJPEG dual-hand streamer")
    parser.add_argument("--video", default=os.path.join(REPO_DIR, "assets", "sample_e1_5s.mp4"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--left_port", type=int, default=9010)
    parser.add_argument("--right_port", type=int, default=9011)
    parser.add_argument("--single_port", type=int, default=0, help="If >0, stream only one hand to this port")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--quality", type=int, default=75, help="JPEG quality 1..100 (matches ESP32 QVGA size)")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to stream (0=loop forever)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[MockESP32] Cannot open video: {args.video}")

    # Pre-encode grayscale JPEG frames once in RAM so the simulator itself uses <0.5% CPU!
    frames_r, frames_l = [], []
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)]
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        if gray.shape != (240, 320):
            gray = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
        ok_r, buf_r = cv2.imencode(".jpg", gray, encode_params)
        ok_l, buf_l = cv2.imencode(".jpg", cv2.flip(gray, 1), encode_params)
        if ok_r and ok_l:
            frames_r.append(buf_r.tobytes())
            frames_l.append(buf_l.tobytes())
    cap.release()
    if not frames_r:
        sys.exit("[MockESP32] No frames encoded.")

    avg_kb = sum(len(b) for b in frames_r) / len(frames_r) / 1024.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    targets = (
        [(args.host, args.single_port, frames_r)]
        if args.single_port > 0
        else [(args.host, args.left_port, frames_l), (args.host, args.right_port, frames_r)]
    )
    print(
        f"[MockESP32] Streaming {len(frames_r)} QVGA grayscale JPEGs (avg {avg_kb:.1f} KB/frame) "
        f"@ {args.fps:.0f} FPS -> {[(h, p) for h, p, _ in targets]}"
    )

    dt = 1.0 / max(args.fps, 1.0)
    t0 = time.perf_counter()
    fid = 0
    try:
        while True:
            now = time.perf_counter()
            if args.duration > 0.0 and (now - t0) >= args.duration:
                break
            idx = fid % len(frames_r)
            esp_us = int((now - t0) * 1_000_000) & 0xFFFFFFFF
            for host, port, flist in targets:
                for pkt in pack_jpeg_to_q3ht(flist[idx], fid, esp_us):
                    sock.sendto(pkt, (host, port))
            fid += 1
            next_t = t0 + fid * dt
            rem = next_t - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        elapsed = max(time.perf_counter() - t0, 1e-3)
        print(f"[MockESP32] Sent {fid} frames/hand in {elapsed:.2f}s ({fid / elapsed:.1f} FPS)")


if __name__ == "__main__":
    main()
