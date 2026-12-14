"""
Ultra-low-latency UDP Chunked-JPEG receiver (`Q3HT` protocol) for ESP32-S3-Zero UVC & ESP32-CAM.

Wire format (16-byte little-endian header + JPEG chunk payload <= 1400 B):
    struct Q3HTHeader {
        char     magic[4];    // "Q3HT"
        uint32_t frame_id;    // monotonically increasing frame counter
        uint32_t esp_us;      // esp_timer_get_time() microseconds (truncated uint32)
        uint16_t chunk_idx;   // 0 .. num_chunks - 1
        uint16_t num_chunks;  // total chunks for this JPEG frame (1..64)
    };

Performance guarantees for VR gaming:
  - Dedicated lightweight daemon thread drains OS UDP socket and retains ONLY the newest
    completed frame (zero stale queue latency, zero TCP head-of-line blocking).
  - Decodes JPEG directly into 1-channel grayscale (`cv2.IMREAD_GRAYSCALE`) to save 3x RAM
    bandwidth and skip BGR->GRAY conversion in the V6 runtime.
  - Event-driven wakeup (`threading.Event`) -> 0% busy-spin CPU while waiting for frames.
"""
import socket
import struct
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

Q3HT_MAGIC = b"Q3HT"
Q3HT_HEADER_FMT = "<4sIIHH"
Q3HT_HEADER_SIZE = struct.calcsize(Q3HT_HEADER_FMT)  # 16 bytes
Q3HT_MAX_PAYLOAD = 1400


def parse_udp_url(url: str):
    """Parse 'udp://:9010' or 'udp://0.0.0.0:9010' -> (bind_host, port)."""
    rest = url[len("udp://"):].strip()
    if "/" in rest:
        rest = rest.split("/", 1)[0]
    if ":" not in rest:
        raise ValueError(f"Invalid UDP URL '{url}' (expected udp://:9010 or udp://0.0.0.0:9010)")
    host, port_s = rest.rsplit(":", 1)
    return (host or "0.0.0.0"), int(port_s)


def pack_jpeg_to_q3ht(jpeg_bytes: bytes, frame_id: int, esp_us: int = 0, max_payload: int = Q3HT_MAX_PAYLOAD):
    """Split a JPEG buffer into Q3HT UDP datagrams (used by mock ESP32 simulator & tests)."""
    total = len(jpeg_bytes)
    num_chunks = max(1, (total + max_payload - 1) // max_payload)
    packets = []
    fid32 = frame_id & 0xFFFFFFFF
    ts32 = esp_us & 0xFFFFFFFF
    for idx in range(num_chunks):
        off = idx * max_payload
        hdr = struct.pack(Q3HT_HEADER_FMT, Q3HT_MAGIC, fid32, ts32, idx, num_chunks)
        packets.append(hdr + jpeg_bytes[off:off + max_payload])
    return packets


class UdpMjpegCapture:
    """
    Drop-in, cv2.VideoCapture-compatible low-latency UDP MJPEG receiver.
    Always returns the single freshest frame with zero buffer buildup.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9010,
        grayscale: bool = True,
        rcvbuf_bytes: int = 262144,
        max_inflight: int = 3,
    ):
        self.host = host
        self.port = int(port)
        self.grayscale = bool(grayscale)
        self.max_inflight = max(2, int(max_inflight))

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf_bytes)
        except OSError:
            pass
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.2)

        self._lock = threading.Lock()
        self._frame_evt = threading.Event()
        self._stop = threading.Event()
        self._latest_frame = None
        self._latest_fid = -1
        self._latest_esp_us = 0
        self._latest_rx_ts = 0.0

        self._frames_ok = 0
        self._frames_dropped = 0
        self._last_peer = None
        self._opened = True

        self._thread = threading.Thread(target=self._rx_loop, name=f"q3ht-udp-{self.port}", daemon=True)
        self._thread.start()

    def isOpened(self) -> bool:
        return self._opened

    def _rx_loop(self):
        inflight = OrderedDict()  # frame_id -> [num_chunks, received_cnt, esp_us, chunks_list]
        decode_flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR

        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) <= Q3HT_HEADER_SIZE:
                continue
            magic, fid, esp_us, cidx, nchunks = struct.unpack_from(Q3HT_HEADER_FMT, data, 0)
            if magic != Q3HT_MAGIC or nchunks == 0 or nchunks > 96 or cidx >= nchunks:
                continue

            # Ignore stale packets belonging to an already-superseded frame
            if self._latest_fid >= 0:
                diff = (fid - self._latest_fid) & 0xFFFFFFFF
                if diff == 0 or diff > 0x7FFFFFFF:
                    continue

            entry = inflight.get(fid)
            if entry is None:
                while len(inflight) >= self.max_inflight:
                    inflight.popitem(last=False)
                    self._frames_dropped += 1
                entry = [nchunks, 0, esp_us, [None] * nchunks]
                inflight[fid] = entry

            if entry[0] != nchunks:
                continue
            chunks = entry[3]
            if chunks[cidx] is None:
                chunks[cidx] = data[Q3HT_HEADER_SIZE:]
                entry[1] += 1

            if entry[1] == nchunks:
                raw_jpeg = b"".join(chunks)
                # Drop this frame and any older incomplete frames
                for old_fid in list(inflight.keys()):
                    inflight.pop(old_fid, None)
                    if old_fid == fid:
                        break
                    self._frames_dropped += 1

                arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
                img = cv2.imdecode(arr, decode_flag)
                if img is None:
                    self._frames_dropped += 1
                    continue

                now = time.perf_counter()
                with self._lock:
                    self._latest_frame = img
                    self._latest_fid = fid
                    self._latest_esp_us = esp_us
                    self._latest_rx_ts = now
                    self._frames_ok += 1
                    self._last_peer = addr
                self._frame_evt.set()

    def read(self, timeout: float = 0.25):
        """Return (True, latest_frame) when a new frame arrives, or (False, None) on timeout."""
        if not self._opened:
            return False, None
        if not self._frame_evt.wait(timeout=timeout):
            return False, None
        with self._lock:
            self._frame_evt.clear()
            frame = self._latest_frame
        return (frame is not None), frame

    def stats(self) -> dict:
        with self._lock:
            return {
                "port": self.port,
                "frames_ok": self._frames_ok,
                "frames_dropped": self._frames_dropped,
                "last_fid": self._latest_fid,
                "last_esp_us": self._latest_esp_us,
                "peer": self._last_peer,
                "age_ms": (time.perf_counter() - self._latest_rx_ts) * 1000.0 if self._latest_rx_ts else -1.0,
            }

    def release(self):
        if not self._opened:
            return
        self._opened = False
        self._stop.set()
        self._frame_evt.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
