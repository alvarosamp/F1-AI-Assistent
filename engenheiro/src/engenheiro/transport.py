"""UDP receiver, recorder and replay of capture files.

Capture format (same as spike-captura/capture.py, read by packets.read_capture):
records of [float64 time][uint16 length][bytes], little-endian.
"""
from __future__ import annotations

import socket
import struct
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from .packets import read_capture

_RECORD = struct.Struct("<dH")
RECV_TIMEOUT_S = 0.5


def _bind(port: int, timeout_s: float) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(timeout_s)
    return sock


def udp_packets(port: int = 20777, *, timeout_s: float = RECV_TIMEOUT_S,
                heartbeat: bool = False, sock=None) -> Iterator[tuple[float, bytes | None]]:
    """Yield (time.time(), datagram) forever from 0.0.0.0:port.

    With heartbeat=True a socket timeout yields (time.time(), None) so the
    caller can run gap detection (Engineer.tick) while the game is silent.
    `sock` (anything with recvfrom/close) replaces the real socket in tests.
    The socket is closed when the generator is closed.
    """
    sock = sock if sock is not None else _bind(port, timeout_s)
    try:
        while True:
            try:
                data, _addr = sock.recvfrom(4096)
            except (socket.timeout, TimeoutError):
                if heartbeat:
                    yield time.time(), None
                continue
            yield time.time(), data
    finally:
        sock.close()


def record(port: int = 20777, seconds: float = 60.0, out: Path = Path("captura.bin"),
           *, sock=None) -> int:
    """Write every datagram received for `seconds` to `out`; return the count."""
    t0 = time.time()
    n = 0
    gen = udp_packets(port, heartbeat=True, sock=sock)
    try:
        with open(out, "wb") as f:
            for now, data in gen:
                if data is not None:
                    f.write(_RECORD.pack(now, len(data)) + data)
                    n += 1
                if time.time() - t0 >= seconds:
                    break
    finally:
        gen.close()
    return n


def replay(path: Path, mode: str = "fast", *,
           sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.monotonic) -> Iterator[tuple[float, bytes]]:
    """Yield (recorded_time, datagram) from a capture file.

    The recorded time is the logical `now` in both modes. "fast" yields as
    fast as possible; "realtime" sleeps to reproduce the recorded deltas.
    """
    if mode not in ("fast", "realtime"):
        raise ValueError(f"unknown replay mode: {mode!r}")
    base_rec = base_wall = None
    for t, data in read_capture(path):
        if mode == "realtime":
            if base_rec is None:
                base_rec, base_wall = t, clock()
            delay = base_wall + (t - base_rec) - clock()
            if delay > 0:
                sleep(delay)
        yield t, data
