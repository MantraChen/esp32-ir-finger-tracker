#!/usr/bin/env python3
"""Minimal UDP JSON receiver example for Unity / VRChat OSC / SteamVR integration."""
import argparse
import json
import socket


def main():
    parser = argparse.ArgumentParser(description="Listen for live V5 hand-tracking UDP JSON packets")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"Listening for Quest 3 V5 hand-tracking JSON on udp://{args.host}:{args.port} ... (Ctrl+C to stop)")

    try:
        while True:
            data, _ = sock.recvfrom(8192)
            pkt = json.loads(data.decode("utf-8"))
            if "left" in pkt or "right" in pkt:
                l_c = pkt.get("left", {}).get("curl01", [])
                r_c = pkt.get("right", {}).get("curl01", [])
                print(f"[DUAL] L={l_c} | R={r_c}")
            else:
                print(f"[{pkt.get('hand', 'right').upper()}] curl01={pkt.get('curl01')} curl_deg={pkt.get('curl_deg')}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
