"""Local read-only web dashboard: StateHub (thread-safe state) + stdlib HTTP/SSE server.

The hub is fed ONLY by events the Engineer publishes (Engineer.snapshot() is never
called from HTTP threads: it writes shared state). Routes: / , /state , /events
(SSE), /health. Everything else is 404; there is no static file serving by path.
"""
from __future__ import annotations

import json
import math
import select
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlsplit

RING_SIZE = 500
MAX_LAPS = 20
MAX_CALLOUTS = 10
HEARTBEAT_S = 15.0
POLL_S = 1.0


def _clean(o, depth: int = 0):
    """numpy -> python, NaN/inf -> None, unknown -> str; raises only on absurd depth."""
    if depth > 12:
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v, depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, depth + 1) for v in o]
    if hasattr(o, "tolist"):
        return _clean(o.tolist(), depth + 1)
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        return _clean(o.item(), depth + 1)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


class StateHub:
    def __init__(self, ring_size: int = RING_SIZE) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._ring: deque[dict] = deque(maxlen=ring_size)
        self._next_id = 1
        self._closed = False
        self._session: dict | None = None
        self._corners: list = []
        self._laps: deque[dict] = deque(maxlen=MAX_LAPS)
        self._best: dict | None = None
        self._callouts: deque[dict] = deque(maxlen=MAX_CALLOUTS)
        self._summary: str | None = None
        self._telemetry: dict | None = None
        self._stats: dict = {}
        self._counters = {"events": 0, "rejected": 0}
        self._by_type: dict[str, int] = {}

    # --- input ---------------------------------------------------------------
    def publish(self, event) -> None:
        """Never raises; non-dict / unserialisable events are counted and dropped."""
        try:
            if not isinstance(event, dict):
                raise TypeError("event must be a dict")
            ev = _clean(event)
            json.dumps(ev, allow_nan=False)
            typ = ev.get("type")
            if not isinstance(typ, str):
                raise ValueError("event without type")
        except Exception:
            try:
                with self._cond:
                    self._counters["rejected"] += 1
            except Exception:
                pass
            return
        try:
            with self._cond:
                ev["wall"] = time.time()
                self._apply(typ, ev)
                ev["id"] = self._next_id
                self._next_id += 1
                self._ring.append(ev)
                self._counters["events"] += 1
                self._by_type[typ] = self._by_type.get(typ, 0) + 1
                self._cond.notify_all()
        except Exception:
            pass

    def _apply(self, typ: str, ev: dict) -> None:
        body = {k: v for k, v in ev.items() if k not in ("type", "id")}
        if typ == "session":
            self._session = body
        elif typ == "corners":
            c = ev.get("corners")
            self._corners = c if isinstance(c, list) else []
        elif typ == "lap":
            self._laps.append({k: ev.get(k) for k in
                               ("lap_num", "time_ms", "valid", "corner_times", "wall")})
            speed = ev.get("speed")
            if ev.get("valid") and isinstance(speed, list) and isinstance(ev.get("time_ms"), int) \
                    and (self._best is None or ev["time_ms"] < self._best["time_ms"]):
                self._best = {"lap_num": ev.get("lap_num"), "time_ms": ev["time_ms"],
                              "speed": speed, "speed_dist": ev.get("speed_dist"),
                              "corner_times": ev.get("corner_times")}
        elif typ == "callout":
            if ev.get("spoken"):
                for old in reversed(self._callouts):  # the queued entry that got spoken
                    if not old.get("spoken") and old.get("text") == ev.get("text") \
                            and not old.get("dropped"):
                        old["spoken"] = True
                        old["spoken_wall"] = ev["wall"]
                        return
            self._callouts.append({k: ev.get(k) for k in
                                   ("kind", "text", "corner", "spoken", "t", "wall", "dropped")})
        elif typ == "summary":
            if ev.get("text"):
                self._summary = ev["text"]
        elif typ == "telemetry":
            self._telemetry = body
        elif typ == "stats":
            self._stats = {k: v for k, v in body.items() if k != "wall"}

    # --- output --------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._cond:
            callouts = [dict(c) for c in self._callouts]
            spoken = [c for c in callouts if c.get("spoken")]
            return json.loads(json.dumps({
                "session": self._session,
                "corners": self._corners,
                "laps": list(self._laps),
                "best_lap": self._best,
                "callouts": callouts,
                "last_spoken": spoken[-1] if spoken else None,
                "summary": self._summary,
                "telemetry": self._telemetry,
                "stats": self._stats,
                "counters": {**self._counters, "by_type": dict(self._by_type)},
                "last_id": self._next_id - 1,
                "server_time": time.time(),
            }))

    def events_since(self, since: int, timeout: float = 0.0) -> tuple[list[dict], bool]:
        """Events with id > since (waits up to timeout if none). Returns (events, closed)."""
        with self._cond:
            if timeout > 0 and not self._closed and self._next_id - 1 <= since:
                self._cond.wait(timeout)
            return [e for e in self._ring if e["id"] > since], self._closed

    def last_id(self) -> int:
        with self._cond:
            return self._next_id - 1

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# --- HTTP ---------------------------------------------------------------------
def _index_bytes() -> bytes:
    return (resources.files("engenheiro") / "static" / "index.html").read_bytes()


def _client_gone(sock) -> bool:
    try:
        r, _, _ = select.select([sock], [], [], 0)
        return bool(r) and sock.recv(1, 2) == b""  # MSG_PEEK
    except (OSError, ValueError):
        return True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_Server"

    def log_message(self, *a) -> None:  # silence
        pass

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        try:
            parts = urlsplit(self.path)
            path, hub = parts.path, self.server.hub
            if path == "/":
                self._send(200, "text/html; charset=utf-8", _index_bytes())
            elif path == "/state":
                self._send(200, "application/json; charset=utf-8",
                           json.dumps(hub.snapshot(), ensure_ascii=False).encode())
            elif path == "/health":
                self._send(200, "application/json", b'{"ok":true}')
            elif path == "/events":
                self._sse(parse_qs(parts.query))
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found")
        except (BrokenPipeError, ConnectionError, OSError):
            self.close_connection = True

    def _sse(self, query: dict) -> None:
        hub = self.server.hub
        raw = (query.get("since") or [self.headers.get("Last-Event-ID")])[0]
        try:
            since = int(raw) if raw is not None else hub.last_id()
        except ValueError:
            since = hub.last_id()
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.write(b"retry: 2000\n\n")
        self.wfile.flush()
        last_write = time.monotonic()
        while not self.server.stopping.is_set():
            events, closed = hub.events_since(since, POLL_S)
            if closed:
                return
            for e in events:
                self.wfile.write(f"id: {e['id']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                                 .encode())
                since = e["id"]
            if events:
                self.wfile.flush()
                last_write = time.monotonic()
            elif time.monotonic() - last_write >= self.server.heartbeat_s:
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
                last_write = time.monotonic()
            if _client_gone(self.connection):
                return


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, hub: StateHub, heartbeat_s: float = HEARTBEAT_S) -> None:
        self.hub = hub
        self.heartbeat_s = heartbeat_s
        self.stopping = threading.Event()
        super().__init__(addr, _Handler)

    def shutdown(self) -> None:
        self.stopping.set()
        self.hub_wake()
        super().shutdown()

    def hub_wake(self) -> None:
        with self.hub._cond:
            self.hub._cond.notify_all()


def serve(hub: StateHub, port: int, host: str = "127.0.0.1",
          heartbeat_s: float = HEARTBEAT_S) -> ThreadingHTTPServer:
    """Bind and return the server; the caller runs serve_forever() (e.g. in a daemon thread)."""
    return _Server((host, port), hub, heartbeat_s)


def start_in_thread(hub: StateHub, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    srv = serve(hub, port, host)
    threading.Thread(target=srv.serve_forever, name="engenheiro-web", daemon=True).start()
    return srv
