#!/usr/bin/env python3
"""Minimal UDP JSON receiver example for Unity / VRChat OSC / SteamVR integration."""
import argparse
import json
import socket


def main():
    parser = argparse.ArgumentParser(description="Listen for live V6 hand-tracking UDP JSON packets")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"Listening for Quest 3 V6 hand-tracking JSON on udp://{args.host}:{args.port} ... (Ctrl+C to stop)")

    try:
        while True:
            data, _ = sock.recvfrom(8192)
            pkt = json.loads(data.decode("utf-8"))
            if "left" in pkt or "right" in pkt:
                l_p = pkt.get("left", {})
                r_p = pkt.get("right", {})
                print(
                    f"[DUAL] L={l_p.get('curl01', [])} (conf={l_p.get('confidence', [])}) | "
                    f"R={r_p.get('curl01', [])} (conf={r_p.get('confidence', [])})"
                )
            else:
                print(
                    f"[{pkt.get('hand', 'right').upper()}] curl01={pkt.get('curl01')} "
                    f"curl_deg={pkt.get('curl_deg')} sigma={pkt.get('sigma_deg')} conf={pkt.get('confidence')}"
                )
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
