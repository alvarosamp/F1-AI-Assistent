"""Task 10: local web dashboard (StateHub + stdlib server + index.html)."""
from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from engenheiro import web
from engenheiro.app import Engineer, build_parser
from engenheiro.speech import FakeSpeaker
from engenheiro.transport import replay
from engenheiro.web import StateHub, serve

FIXTURE = Path(__file__).parent / "data" / "captura_10s.bin"
INDEX = Path(web.__file__).parent / "static" / "index.html"


@pytest.fixture
def srv():
    hub = StateHub()
    server = serve(hub, 0, heartbeat_s=0.3)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    yield hub, server
    server.shutdown()
    server.server_close()
    th.join(5)


def get(server, path, timeout=5):
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r, body


def sse_open(server, path="/events"):
    s = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=1)
    port = server.server_address[1]
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
    return s


def sse_read_until(s, needle: bytes, secs=5.0) -> bytes:
    buf, end = b"", time.time() + secs
    while needle not in buf and time.time() < end:
        try:
            chunk = s.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            break
        buf += chunk
    return buf


def lap_event(n=1, ms=90000, valid=True, speed=None):
    return {"type": "lap", "lap_num": n, "time_ms": ms, "valid": valid,
            "corner_times": {"1": 5000}, "speed": speed or [100, 200, 150],
            "speed_dist": [0, 100, 200]}


# --- hub ---------------------------------------------------------------------
def test_state_snapshot_roundtrip():
    hub = StateHub()
    hub.publish({"type": "session", "track_id": 3, "track_length_m": 5000, "session_type": 13})
    hub.publish({"type": "corners", "corners": [{"number": 1, "brake_start_m": 100.0,
                                                 "apex_m": 150.0, "exit_m": 200.0,
                                                 "min_speed_kph": 80}]})
    hub.publish(lap_event(1, 91000))
    hub.publish(lap_event(2, 90000))
    hub.publish(lap_event(3, 95000, valid=False))
    hub.publish({"type": "callout", "kind": "corner", "text": "freia tarde", "corner": 1,
                 "spoken": False, "t": 1.0})
    hub.publish({"type": "callout", "kind": "corner", "text": "freia tarde", "corner": 1,
                 "spoken": True, "t": 1.5})
    hub.publish({"type": "summary", "text": "bom ritmo"})
    hub.publish({"type": "summary", "text": None})
    hub.publish({"type": "telemetry", "speed_kph": 250, "gear": 6})
    hub.publish({"type": "stats", "packets": 10, "orders_enabled": False})
    snap = json.loads(json.dumps(hub.snapshot()))
    assert snap["session"]["track_id"] == 3
    assert snap["corners"][0]["number"] == 1
    assert [l["lap_num"] for l in snap["laps"]] == [1, 2, 3]
    assert snap["best_lap"]["time_ms"] == 90000 and snap["best_lap"]["speed"] == [100, 200, 150]
    assert len(snap["callouts"]) == 1 and snap["callouts"][0]["spoken"] is True
    assert snap["last_spoken"]["text"] == "freia tarde"
    assert snap["summary"] == "bom ritmo"
    assert snap["telemetry"]["speed_kph"] == 250
    assert snap["stats"]["orders_enabled"] is False
    assert snap["last_id"] == 11 and snap["counters"]["by_type"]["lap"] == 3


def test_hub_bounds_laps_callouts_and_ring():
    hub = StateHub(ring_size=50)
    for i in range(200):
        hub.publish(lap_event(i, 90000 + i))
        hub.publish({"type": "callout", "text": f"c{i}", "spoken": False})
    snap = hub.snapshot()
    assert len(snap["laps"]) == 20 and len(snap["callouts"]) == 10
    evs, _ = hub.events_since(0)
    assert len(evs) == 50 and evs[-1]["id"] == 400 and snap["last_id"] == 400
    ids = [e["id"] for e in evs]
    assert ids == sorted(ids)


def test_hub_never_raises_on_garbage():
    hub = StateHub()
    cyc: dict = {"type": "x"}
    cyc["self"] = cyc
    for bad in (None, 5, "s", [1], {}, {"type": 3}, {"type": "lap", "speed": object()}, cyc,
                {"type": "telemetry", "speed_kph": float("nan"), "x": np.float32(1.5),
                 "arr": np.array([1, 2, np.nan]), "i": np.int64(3)},
                {"type": "stats", "bad": {1, 2}}):
        hub.publish(bad)
    snap = hub.snapshot()
    json.dumps(snap, allow_nan=False)
    assert snap["telemetry"]["speed_kph"] is None
    assert snap["telemetry"]["arr"] == [1.0, 2.0, None] and snap["telemetry"]["x"] == 1.5
    assert snap["counters"]["rejected"] >= 5


def test_hub_thread_safety_smoke():
    hub = StateHub()
    stop = threading.Event()
    errors = []

    def pub(k):
        for i in range(300):
            hub.publish({"type": "telemetry", "speed_kph": i, "k": k})
            hub.publish(lap_event(i))
            hub.publish({"type": "callout", "text": "t", "spoken": i % 2 == 0})

    def read():
        try:
            while not stop.is_set():
                json.dumps(hub.snapshot())
                hub.events_since(0)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    readers = [threading.Thread(target=read) for _ in range(3)]
    pubs = [threading.Thread(target=pub, args=(k,)) for k in range(4)]
    for t in readers + pubs:
        t.start()
    for t in pubs:
        t.join(30)
    stop.set()
    for t in readers:
        t.join(5)
    assert not errors and hub.snapshot()["last_id"] == 4 * 900
    ids = [e["id"] for e in hub.events_since(0)[0]]
    assert ids == sorted(set(ids))


# --- server ------------------------------------------------------------------
def test_state_endpoint_json(srv):
    hub, server = srv
    hub.publish({"type": "session", "track_id": 7})
    r, body = get(server, "/state")
    assert r.status == 200 and r.getheader("Content-Type").startswith("application/json")
    d = json.loads(body)
    for k in ("session", "corners", "laps", "best_lap", "callouts", "summary", "telemetry",
              "stats", "counters", "last_id"):
        assert k in d
    assert d["session"]["track_id"] == 7


def test_index_served(srv):
    _, server = srv
    r, body = get(server, "/")
    assert r.status == 200 and "text/html" in r.getheader("Content-Type")
    assert b"Engenheiro" in body and b"EventSource" in body


def test_health_404_and_traversal(srv):
    _, server = srv
    r, body = get(server, "/health")
    assert r.status == 200 and json.loads(body) == {"ok": True}
    for p in ("/nope", "/static/index.html", "/static/../x", "/../etc/passwd",
              "/%2e%2e/%2e%2e/etc/passwd", "/..%2f..%2fetc/passwd", "//etc/passwd",
              "/state/x", "/index.html", "/events/x"):
        r, _ = get(server, p)
        assert r.status == 404, p


def test_read_only_no_write_routes(srv):
    _, server = srv
    for m in ("POST", "PUT", "DELETE"):
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        c.request(m, "/state", body=b"{}")
        r = c.getresponse()
        r.read()
        assert r.status in (501, 405)
        c.close()


def test_cache_headers(srv):
    _, server = srv
    for p in ("/", "/state", "/health", "/nope"):
        r, _ = get(server, p)
        assert r.getheader("Cache-Control") == "no-store", p
    s = sse_open(server)
    head = sse_read_until(s, b"\r\n\r\n")
    s.close()
    assert b"text/event-stream" in head and b"no-store" in head


def test_sse_streams_published_event(srv):
    hub, server = srv
    s = sse_open(server)
    sse_read_until(s, b"retry:")
    time.sleep(0.2)
    hub.publish({"type": "callout", "text": "olá", "spoken": True})
    buf = sse_read_until(s, "olá".encode())
    s.close()
    text = buf.decode()
    assert "id: 1\n" in text
    data = [l for l in text.splitlines() if l.startswith("data: ")][-1][6:]
    assert json.loads(data)["text"] == "olá"


def test_sse_since_resume_and_last_event_id(srv):
    hub, server = srv
    for i in range(5):
        hub.publish({"type": "callout", "text": f"m{i}"})
    s = sse_open(server, "/events?since=3")
    buf = sse_read_until(s, b"m4")
    s.close()
    assert b"m3" in buf and b"m4" in buf and b"m2" not in buf
    s = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=1)
    s.sendall(f"GET /events HTTP/1.1\r\nHost: 127.0.0.1:{server.server_address[1]}\r\n"
              "Last-Event-ID: 4\r\n\r\n".encode())
    buf = sse_read_until(s, b"m4")
    s.close()
    assert b"m4" in buf and b"m3" not in buf


def test_sse_heartbeat_and_no_thread_leak(srv):
    hub, server = srv
    base = threading.active_count()
    socks = [sse_open(server) for _ in range(3)]
    assert b": heartbeat" in sse_read_until(socks[0], b": heartbeat", 5)
    for s in socks:
        s.close()
    deadline = time.time() + 6
    while threading.active_count() > base and time.time() < deadline:
        time.sleep(0.1)
    assert threading.active_count() <= base


def test_sse_handlers_exit_on_server_shutdown():
    hub = StateHub()
    server = serve(hub, 0, heartbeat_s=30)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = threading.active_count()
    s = sse_open(server)
    sse_read_until(s, b"retry:")
    assert threading.active_count() > base  # handler thread running
    server.shutdown()
    server.server_close()
    th.join(5)
    deadline = time.time() + 5
    while threading.active_count() > base - 1 and time.time() < deadline:
        time.sleep(0.1)
    assert threading.active_count() <= base - 1  # serve thread and handler both gone
    s.close()


def test_server_binds_localhost_only_by_default(srv):
    _, server = srv
    assert server.server_address[0] == "127.0.0.1"
    assert server.server_address[1] > 0


# --- CLI / engineer ------------------------------------------------------------
def test_cli_web_flags():
    p = build_parser()
    a = p.parse_args(["live"])
    assert a.web is None and a.web_host == "127.0.0.1"
    assert p.parse_args(["live", "--web"]).web == 8765
    a = p.parse_args(["replay", "x.bin", "--web", "9000", "--web-host", "0.0.0.0"])
    assert a.web == 9000 and a.web_host == "0.0.0.0"


def test_lap_event_has_downsampled_speed():
    from conftest import make_trace
    hub = StateHub()
    eng = Engineer(FakeSpeaker(), publish=hub.publish, on_summary=None)
    eng.key = ("k",)
    eng._on_lap_closed(make_trace([(300.0, 380.0, 80.0, None)]), 1)
    ev = [e for e in hub.events_since(0)[0] if e["type"] == "lap"][0]
    assert 0 < len(ev["speed"]) <= 200 and len(ev["speed"]) == len(ev["speed_dist"])
    assert all(isinstance(v, int) for v in ev["speed"]) and "corner_times" in ev


# --- end to end --------------------------------------------------------------
def test_end_to_end_replay_feeds_hub(srv):
    hub, server = srv
    eng = Engineer(FakeSpeaker(), publish=hub.publish, on_summary=None)
    for now, data in replay(FIXTURE, "fast"):
        eng.handle(now, data)
    eng.finish()
    d = json.loads(get(server, "/state")[1])
    assert d["session"] is not None and d["telemetry"] is not None
    assert d["stats"].get("orders_enabled") is not None


def test_index_has_no_external_urls_or_innerhtml():
    html = INDEX.read_text(encoding="utf-8")
    assert not re.search(r"https?://", html)
    assert "innerHTML" not in html and "document.write" not in html and "eval(" not in html
    assert not re.search(r"(src|href)\s*=\s*[\"']?(//|[a-z]+:)", html)


# --- fix round 1 ---------------------------------------------------------------
def test_reconnect_prefers_last_event_id_over_since(srv):
    hub, server = srv
    for i in range(5):
        hub.publish({"type": "callout", "text": f"m{i}"})
    s = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=1)
    s.sendall(b"GET /events?since=0 HTTP/1.1\r\nHost: x\r\nLast-Event-ID: 4\r\n\r\n".replace(
        b"Host: x", f"Host: 127.0.0.1:{server.server_address[1]}".encode()))
    buf = sse_read_until(s, b"m4")
    s.close()
    assert b"m4" in buf and b"m3" not in buf and b"m0" not in buf


def test_since_beyond_latest_sends_reset(srv):
    hub, server = srv
    hub.publish({"type": "callout", "text": "a"})
    s = sse_open(server, "/events?since=999")
    buf = sse_read_until(s, b'"reset"')
    s.close()
    assert b'"type":"reset"' in buf


def test_since_older_than_ring_sends_reset():
    hub = StateHub(ring_size=10)
    server = serve(hub, 0, heartbeat_s=0.3)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        for i in range(30):
            hub.publish({"type": "callout", "text": f"m{i}"})
        s = sse_open(server, "/events?since=3")
        buf = sse_read_until(s, b'"reset"')
        s.close()
        assert b'"type":"reset"' in buf and b"m5" not in buf
        s = sse_open(server, "/events?since=25")
        assert b"m29" in sse_read_until(s, b"m29")
        s.close()
    finally:
        server.shutdown()
        server.server_close()
        th.join(5)


def test_reference_event_clears_best_laps_corners():
    hub = StateHub()
    hub.publish({"type": "corners", "corners": [{"number": 1}]})
    hub.publish(lap_event(1, 90000))
    assert hub.snapshot()["best_lap"] and hub.snapshot()["laps"]
    hub.publish({"type": "reference", "key": "abc", "corners": []})
    s = hub.snapshot()
    assert s["best_lap"] is None and s["laps"] == [] and s["corners"] == []
    assert s["reference_key"] == "abc"
    hub.publish(lap_event(2, 80000))
    hub.publish({"type": "reset"})
    assert hub.snapshot()["best_lap"] is None


def test_car_event_in_snapshot():
    hub = StateHub()
    hub.publish({"type": "car", "fuel_remaining_laps": 2.5, "tyre_wear": [1, 2, 3, 4],
                 "tyre_surface": [90, 91, 92, 93], "brake_temps": [400, 410, 420, 430]})
    car = hub.snapshot()["car"]
    assert car["fuel_remaining_laps"] == 2.5 and car["brake_temps"][3] == 430


def test_host_allowlist(srv):
    _, server = srv
    port = server.server_address[1]
    for host, code in ((f"127.0.0.1:{port}", 200), (f"localhost:{port}", 200),
                       (f"[::1]:{port}", 200), ("evil.example", 403),
                       (f"evil.example:{port}", 403), ("127.0.0.1:1", 403)):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.putrequest("GET", "/health", skip_host=True)
        c.putheader("Host", host)
        c.endheaders()
        r = c.getresponse()
        r.read()
        c.close()
        assert r.status == code, host
        assert r.getheader("Cache-Control") == "no-store"


def test_handler_timeout_attribute():
    assert web._Handler.timeout == 30


def test_downsample_drops_nan_inf():
    from engenheiro.app import _downsample
    from engenheiro.laps import LapTrace
    d = np.arange(10) * 5.0
    v = np.array([100, np.nan, 120, np.inf, 130, 140, -np.inf, 150, 160, 170.0])
    sp, ds = _downsample(LapTrace(d, v, np.zeros(10), np.ones(10), 90000, True))
    assert len(sp) == len(ds) == 7 and all(isinstance(x, int) for x in sp)
    assert 5 not in ds and 15 not in ds and 30 not in ds
    assert _downsample(LapTrace(d, np.full(10, np.nan), d, d, 1, True)) == ([], [])


def test_engineer_publishes_reference_and_car():
    hub = StateHub()
    eng = Engineer(FakeSpeaker(), publish=hub.publish, on_summary=None)
    for now, data in replay(FIXTURE, "fast"):
        eng.handle(now, data)
    types = {e["type"] for e in hub.events_since(0)[0]}
    assert "reference" in types and "car" in types


def test_index_shows_callout_times_and_dedupes():
    html = INDEX.read_text(encoding="utf-8")
    assert "clock(c.spoken_wall || c.wall)" in html
    assert "ev.id <= S.lastId" in html and "clearTimeout(timer)" in html


# --- fix round 2 ---------------------------------------------------------------
def _hot_wheel(tyre, brake):
    from types import SimpleNamespace
    hub = StateHub()
    eng = Engineer(FakeSpeaker(), publish=hub.publish, on_summary=None)
    eng._publish_car(SimpleNamespace(tyre_surface=tyre, brake_temps=brake))
    car, thr = hub.snapshot()["car"], hub.snapshot()["thresholds"]
    return (car["wheels"][[i for i, t in enumerate(car["tyre_surface"]) if t > thr["tyre_max_c"]][0]],
            car["wheels"][[i for i, b in enumerate(car["brake_temps"]) if b > thr["brake_max_c"]][0]])


def test_car_wheel_labels_follow_packet_order():
    assert _hot_wheel([200, 90, 90, 90], [5000, 1, 1, 1]) == ("RL", "RL")
    assert _hot_wheel([90, 90, 90, 200], [1, 1, 1, 5000]) == ("FR", "FR")
    assert _hot_wheel([90, 200, 90, 90], [1, 5000, 1, 1]) == ("RR", "RR")
    assert _hot_wheel([90, 90, 200, 90], [1, 1, 5000, 1]) == ("FL", "FL")


def test_state_exposes_thresholds_from_config():
    from engenheiro import config
    t = StateHub().snapshot()["thresholds"]
    assert t == {"tyre_max_c": config.TYRE_SURFACE_MAX_C, "brake_max_c": config.BRAKE_TEMP_MAX_C,
                 "fuel_warn_laps": config.FUEL_LAPS_WARN}
    html = INDEX.read_text(encoding="utf-8")
    assert "S.thr" in html and "= 105" not in html and "TYRE_MAX = 105" not in html
