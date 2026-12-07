"""Task 9: transport (udp/record/replay) and Engineer wiring."""
from __future__ import annotations

import socket
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engenheiro import app, config
from engenheiro.app import Engineer, build_parser
from engenheiro.packets import (DAMAGE_STRUCT, HEADER, LAP_STRUCT, PACKET_SIZES_2026,
                                SETUP_STRUCT, STATUS_STRUCT, TELEMETRY_STRUCT, CarDamage,
                                read_capture)
from engenheiro.rules import Callout
from engenheiro.speech import FakeSpeaker
from engenheiro.transport import record, replay, udp_packets

from conftest import make_trace

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "captura_10s.bin"
FULL = DATA / "captura_completa.bin"
TRACK_M = 2000
UID = 1234


# --- synthetic packet builders -----------------------------------------------
def packet(pid: int, body: bytes = b"", uid: int = UID, t: float = 1.0) -> bytes:
    head = HEADER.pack(2026, 25, 1, 0, 1, pid, uid, t, 0, 0, 0, 255)
    size = PACKET_SIZES_2026[pid]
    return (head + body).ljust(size, b"\0")


def telemetry_pkt(speed=200, throttle=1.0, brake=0.0, surface=90, steer=0.0) -> bytes:
    vals = list(TELEMETRY_STRUCT.unpack(bytes(TELEMETRY_STRUCT.size)))
    vals[0], vals[1], vals[3] = int(speed), float(throttle), float(brake)
    vals[2] = float(steer)
    vals[14:18] = [surface] * 4
    return packet(6, TELEMETRY_STRUCT.pack(*vals))


def lap_pkt(lap_num: int, dist: float, last_lap_ms=90000, invalid=0) -> bytes:
    vals = list(LAP_STRUCT.unpack(bytes(LAP_STRUCT.size)))
    vals[0], vals[10], vals[14], vals[18] = last_lap_ms, float(dist), lap_num, invalid
    return packet(2, LAP_STRUCT.pack(*vals))


def session_pkt(track_id=3, length=TRACK_M, paused=0, weather=0, stype=13) -> bytes:
    body = bytearray(PACKET_SIZES_2026[1] - HEADER.size)
    struct.pack_into("<BbbBH", body, 0, weather, 30, 20, 5, length)
    struct.pack_into("<Bb", body, 6, stype, track_id)
    struct.pack_into("<B", body, 14, paused)
    return packet(1, bytes(body))


def setup_pkt(front_wing=20) -> bytes:
    vals = list(SETUP_STRUCT.unpack(bytes(SETUP_STRUCT.size)))
    vals[0] = front_wing
    return packet(5, SETUP_STRUCT.pack(*vals))


def damage_pkt() -> bytes:
    return packet(10, bytes(DAMAGE_STRUCT.size))


def status_pkt() -> bytes:
    vals = list(STATUS_STRUCT.unpack(bytes(STATUS_STRUCT.size)))
    vals[7] = 20.0  # fuel_remaining_laps: plenty
    return packet(7, STATUS_STRUCT.pack(*vals))


def event_pkt(code: str) -> bytes:
    return packet(3, code.encode("ascii"))


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self, dt=0.02):
        self.t += dt
        return self.t


class SpySpeaker(FakeSpeaker):
    """Records the lap distance at the moment of each phrase."""

    def __init__(self):
        super().__init__()
        self.eng = None
        self.at: list[float] = []

    def speak(self, text):
        super().speak(text)
        self.at.append(self.eng.snapshot()["lap_distance_m"])


def make_engineer(tmp_path, speaker=None, **kw):
    sp = speaker or FakeSpeaker()
    eng = Engineer(sp, out_dir=tmp_path / "out", **kw)
    if isinstance(sp, SpySpeaker):
        sp.eng = eng
    return eng, sp


def start(eng, clock, front_wing=20):
    eng.handle(clock(), session_pkt())
    eng.handle(clock(), setup_pkt(front_wing))
    eng.handle(clock(), damage_pkt())


def drive_lap(eng, clock, lap_num, brake_start=300.0, invalid=0, last_lap_ms=90000):
    """One lap on a 2000 m track with one corner (apex 400 m, 100 km/h)."""
    tr = make_trace([(brake_start, 400.0, 100.0, None)])
    for i, d in enumerate(tr.distance_m):
        eng.handle(clock(), lap_pkt(lap_num, float(d), last_lap_ms, invalid))
        eng.handle(clock(), telemetry_pkt(tr.speed_kph[i], tr.throttle[i], tr.brake[i]))


def first_sample(eng, clock, lap_num):
    eng.handle(clock(), lap_pkt(lap_num, 0.0))
    eng.handle(clock(), telemetry_pkt())


# --- replay of the real fixture --------------------------------------------------
def test_replay_fixture_fast_no_crash(tmp_path):
    events = []
    eng, sp = make_engineer(tmp_path, publish=events.append)
    for now, data in replay(FIXTURE, "fast"):
        eng.handle(now, data)
    eng.finish()
    assert eng.stats["errors"] == 0
    assert eng.stats["packets"] > 1000
    # first lap: silent about corners
    assert not [e for e in events if e["type"] == "callout" and e["corner"] is not None]
    assert not [t for t in sp.spoken if t.startswith(("Curva", "Saída", "Melhor:"))]
    assert eng.snapshot()["track_id"] == 3


@pytest.mark.skipif(not FULL.exists(), reason="captura_completa.bin not supplied")
def test_full_capture_speaks_after_three_valid_laps(tmp_path):
    events = []
    eng, sp = make_engineer(tmp_path, publish=events.append)
    for now, data in replay(FULL, "fast"):
        eng.handle(now, data)
    eng.finish()
    assert eng.stats["errors"] == 0
    valid_before = 0
    first = None
    for e in events:
        if e["type"] == "lap" and e["valid"]:
            valid_before += 1
        if e["type"] == "callout" and e["corner"] is not None:
            first = valid_before
            break
    assert first is not None and first >= 3


# --- silence rules -----------------------------------------------------------------
def queue_something(eng, sp, now):
    sp.busy = True  # keep it queued
    eng.queue.push(Callout("state", "Pneu FL quente.", None, 1, now), now)
    assert eng.queue.queued is not None


def test_pause_clears_queue(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    queue_something(eng, sp, c.t)
    eng.handle(c(), session_pkt(paused=0))
    assert eng.queue.queued is not None
    eng.handle(c(), session_pkt(paused=1))
    assert eng.queue.queued is None
    assert eng.snapshot()["paused"] is True


def test_telemetry_gap_over_2s_clears_queue(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    eng.handle(c(), telemetry_pkt())
    queue_something(eng, sp, c.t)
    eng.handle(c(1.5), telemetry_pkt())          # 1.5 s: no gap
    assert eng.queue.queued is not None
    eng.handle(c(2.5), telemetry_pkt())          # 2.5 s: gap
    assert eng.queue.queued is None
    assert eng.stats["gaps"] == 1


def test_tick_without_packets_clears_queue_after_gap(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    eng.handle(c(), telemetry_pkt())
    queue_something(eng, sp, c.t)
    eng.tick(c.t + 1.0)
    assert eng.queue.queued is not None
    eng.tick(c.t + 2.1)
    assert eng.queue.queued is None
    eng.tick(c.t + 3.0)
    assert eng.stats["gaps"] == 1  # counted once per gap


def test_flashback_clears_queue(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    queue_something(eng, sp, c.t)
    eng.handle(c(), event_pkt("FLBK"))
    assert eng.queue.queued is None


def test_red_flag_clears_queue(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    queue_something(eng, sp, c.t)
    eng.handle(c(), event_pkt("RDFL"))
    assert eng.queue.queued is None


def test_unknown_packets_counted_not_crashing(tmp_path):
    eng, _ = make_engineer(tmp_path)
    eng.handle(1.0, b"\x01\x02")                                   # too short
    eng.handle(1.1, HEADER.pack(2026, 25, 1, 0, 1, 99, UID, 1.0, 0, 0, 0, 255) + b"x" * 50)
    eng.handle(1.2, telemetry_pkt() + b"\0")                       # wrong size
    eng.handle(1.3, packet(11))                                    # history: ignored, counted
    assert eng.stats["unknown"] == 3
    assert eng.stats["ignored"] == 1
    assert eng.stats["errors"] == 0
    assert eng.stats["packets"] == 4


def test_decoder_exception_counted_not_raised(tmp_path, monkeypatch):
    eng, _ = make_engineer(tmp_path)

    def boom(*a, **k):
        raise ValueError("bad")

    monkeypatch.setattr(app, "decode_car_telemetry", boom)
    eng.handle(1.0, telemetry_pkt())
    eng.handle(1.1, telemetry_pkt())
    assert eng.stats["errors"] == 2


def test_damage_packet_routed_to_on_state(tmp_path, monkeypatch):
    eng, _ = make_engineer(tmp_path)
    calls = []
    monkeypatch.setattr(eng.engine, "on_state", lambda *a: calls.append(a) or [])
    eng.handle(5.0, damage_pkt())
    assert len(calls) == 1
    tel, status, dmg, now = calls[0]
    assert tel is None and status is None and isinstance(dmg, CarDamage) and now == 5.0


def test_damage_reaches_real_engine(tmp_path):
    eng, _ = make_engineer(tmp_path)
    eng.handle(5.0, damage_pkt())
    eng.engine.last_block_reason = None
    assert eng.engine._block_reason() is None  # damage now known, no damage


# --- laps, corners, references -------------------------------------------------------
def test_track_or_setup_change_resets_reference(tmp_path):
    events = []
    eng, sp = make_engineer(tmp_path, publish=events.append)
    c = Clock()
    start(eng, c)
    for lap in (1, 2, 3):
        drive_lap(eng, c, lap)
    key_a = eng.key
    drive_lap(eng, c, 4, brake_start=310.0)  # closes lap 3; lap 4 brakes 10 m late
    corner_callouts = [e for e in events if e["type"] == "callout" and e["corner"] is not None]
    assert corner_callouts and corner_callouts[0]["kind"] == "describe"
    assert eng.engine._key == key_a

    # setup change -> new key, history reset, silent about corners again
    eng.handle(c(), setup_pkt(front_wing=30))
    assert eng.key != key_a and eng.engine._key == eng.key
    assert eng.engine._traces == []
    n = len(events)
    drive_lap(eng, c, 5, brake_start=280.0)
    drive_lap(eng, c, 6, brake_start=280.0)
    assert not [e for e in events[n:] if e["type"] == "callout" and e["corner"] is not None]

    # track change -> new key too
    eng.handle(c(), session_pkt(track_id=7))
    assert eng.key[0] == 7 and eng.engine._key == eng.key


def test_never_speaks_inside_a_corner(tmp_path, monkeypatch):
    sp = SpySpeaker()
    eng, _ = make_engineer(tmp_path, speaker=sp)
    c = Clock()
    start(eng, c)
    real = eng.engine.on_state

    def on_state(tel, status, dmg, now):  # a state warning raised mid-corner
        out = real(tel, status, dmg, now)
        lap = eng.snapshot()["lap_distance_m"]
        if tel is not None and lap is not None and 340 <= lap < 345 \
                and eng.corner_map.corners():
            out.append(Callout("state", "Pneu FL quente.", None, 1, now))
        return out

    monkeypatch.setattr(eng.engine, "on_state", on_state)
    for lap in (1, 2, 3):
        drive_lap(eng, c, lap)
    drive_lap(eng, c, 4, brake_start=310.0)
    corners = eng.corner_map.corners()
    assert corners
    assert "Pneu FL quente." in sp.spoken and len(sp.spoken) == len(sp.at)
    for d in sp.at:
        assert not any(k.brake_start_m <= d < k.exit_m for k in corners), (d, corners)
    # the corner describe is spoken at (not before) the corner exit
    assert any(d == corners[0].exit_m for d in sp.at)


def orders_scenario(tmp_path, monkeypatch, **kw):
    events = []
    eng, sp = make_engineer(tmp_path, publish=events.append, **kw)
    c = Clock()
    start(eng, c)
    monkeypatch.setattr(eng.engine, "on_corner_exit", lambda corner, lap, now: Callout(
        "order", "Freie 2 m mais tarde.", corner.number, 2, now))
    drive_lap(eng, c, 1)
    drive_lap(eng, c, 2)
    return eng, sp, events


def test_orders_disabled_by_default_drops_order_callouts(tmp_path, monkeypatch):
    assert config.ORDERS_ENABLED is False
    eng, sp, events = orders_scenario(tmp_path, monkeypatch)
    assert eng.orders_enabled is False
    assert sp.spoken == []
    assert eng.stats["orders_dropped"] >= 1
    ev = [e for e in events if e["type"] == "callout"]
    assert ev and all(e["kind"] == "order" and e["spoken"] is False for e in ev)


def test_orders_enabled_passes_them(tmp_path, monkeypatch):
    eng, sp, events = orders_scenario(tmp_path, monkeypatch, orders_enabled=True)
    assert sp.spoken == ["Freie 2 m mais tarde."]
    assert any(e["type"] == "callout" and e["spoken"] is True for e in events)


def test_orders_dropped_from_state_path_too(tmp_path, monkeypatch):
    eng, sp = make_engineer(tmp_path)
    monkeypatch.setattr(eng.engine, "on_state", lambda *a: [Callout("order", "x y", 1, 2, 1.0)])
    eng.handle(1.0, damage_pkt())
    assert eng.queue.queued is None and eng.stats["orders_dropped"] == 1


# --- summary --------------------------------------------------------------------------
class FakeClient:
    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(text=f"Resumo {len(self.calls)}")])


def test_summary_called_every_5_valid_laps(tmp_path):
    client, texts, events = FakeClient(), [], []
    eng, _ = make_engineer(tmp_path, client=client, on_summary=texts.append,
                           publish=events.append)
    c = Clock()
    start(eng, c)
    for lap in range(1, 5):
        drive_lap(eng, c, lap)
    first_sample(eng, c, 5)  # closes lap 4
    eng.join_workers()
    assert client.calls == []
    drive_lap(eng, c, 5)
    first_sample(eng, c, 6)  # closes lap 5
    eng.join_workers()
    assert len(client.calls) == 1
    for lap in range(6, 11):
        drive_lap(eng, c, lap)
    first_sample(eng, c, 11)  # closes lap 10
    eng.join_workers()
    assert len(client.calls) == 2
    assert texts == ["Resumo 1", "Resumo 2"]
    assert [e["text"] for e in events if e["type"] == "summary"] == texts
    assert len(list((tmp_path / "out").glob("summary_*.txt"))) == 2
    # SEND with nothing new: no extra call
    eng.handle(c(), event_pkt("SEND"))
    eng.join_workers()
    assert len(client.calls) == 2


def test_summary_at_send_event(tmp_path):
    client = FakeClient()
    eng, _ = make_engineer(tmp_path, client=client, on_summary=lambda t: None)
    c = Clock()
    start(eng, c)
    drive_lap(eng, c, 1)
    first_sample(eng, c, 2)
    eng.handle(c(), event_pkt("SEND"))
    eng.join_workers()
    assert len(client.calls) == 1
    payload = client.calls[0]["messages"][0]["content"]
    assert '"lap_count": 1' in payload


def test_summary_runs_in_worker_thread(tmp_path):
    import threading
    gate = threading.Event()

    class SlowClient(FakeClient):
        def create(self, **kw):
            gate.wait(5)
            return super().create(**kw)

    client = SlowClient()
    eng, _ = make_engineer(tmp_path, client=client, on_summary=lambda t: None)
    c = Clock()
    start(eng, c)
    drive_lap(eng, c, 1)
    first_sample(eng, c, 2)
    eng.handle(c(), event_pkt("SEND"))   # returns although the client blocks
    eng.handle(c(), telemetry_pkt())
    assert client.calls == []
    gate.set()
    eng.join_workers()
    assert len(client.calls) == 1


# --- publish hook --------------------------------------------------------------------
def test_publish_hook_receives_events_and_errors_are_swallowed(tmp_path):
    events = []
    eng, _ = make_engineer(tmp_path, publish=events.append)
    c = Clock()
    start(eng, c)
    drive_lap(eng, c, 1)
    first_sample(eng, c, 2)
    types = {e["type"] for e in events}
    assert {"session", "lap", "corners", "telemetry", "stats"} <= types
    s = next(e for e in events if e["type"] == "session")
    assert s == {"type": "session", "track_id": 3, "track_length_m": TRACK_M,
                 "session_type": 13, "weather": 0, "paused": False}
    lap = next(e for e in events if e["type"] == "lap")
    assert lap["lap_num"] == 1 and lap["valid"] is True and lap["time_ms"] == 90000
    assert "1" in lap["corner_times"] or 1 in lap["corner_times"]
    corners = next(e for e in events if e["type"] == "corners")["corners"]
    assert corners[0]["number"] == 1 and set(corners[0]) == {
        "number", "brake_start_m", "apex_m", "exit_m", "min_speed_kph"}
    # telemetry throttled to <= 5/s (logical time)
    tel = [e for e in events if e["type"] == "telemetry"]
    span = c.t - 100.0
    assert len(tel) <= 5 * span + 1
    assert set(tel[0]) == {"type", "speed_kph", "throttle", "brake", "gear",
                           "lap_distance_m", "lap_num"}

    def bad(e):
        raise RuntimeError("dashboard down")

    eng2, _ = make_engineer(tmp_path, publish=bad)
    c2 = Clock()
    start(eng2, c2)
    drive_lap(eng2, c2, 1)
    assert eng2.stats["errors"] == 0
    assert eng2.stats["publish_errors"] > 0


def test_snapshot_latest_values(tmp_path):
    eng, _ = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    eng.handle(c(), lap_pkt(1, 123.0))
    eng.handle(c(), telemetry_pkt(speed=250))
    eng.handle(c(), status_pkt())
    s = eng.snapshot()
    assert s["speed_kph"] == 250 and s["lap_distance_m"] == 123.0 and s["lap_num"] == 1
    assert s["track_id"] == 3 and s["orders_enabled"] is False
    assert isinstance(s["stats"], dict) and s["corners"] == []
    import json
    json.dumps(s)


# --- transport ---------------------------------------------------------------------------
class FakeSocket:
    def __init__(self, datagrams):
        self.datagrams = list(datagrams)
        self.closed = False

    def recvfrom(self, n):
        if self.datagrams:
            return self.datagrams.pop(0), ("127.0.0.1", 5000)
        raise socket.timeout

    def close(self):
        self.closed = True


def test_udp_packets_yields_and_heartbeats():
    sock = FakeSocket([b"abc", b"de"])
    it = udp_packets(sock=sock, heartbeat=True)
    a, b, h = next(it), next(it), next(it)
    assert a[1] == b"abc" and b[1] == b"de" and h[1] is None
    assert isinstance(a[0], float)


def test_record_replay_round_trip(tmp_path):
    datagrams = [d for _, d in read_capture(FIXTURE)][:50]
    out = tmp_path / "rec.bin"
    sock = FakeSocket(datagrams)
    n = record(seconds=0.2, out=out, sock=sock)
    assert n == 50 and sock.closed
    got = list(replay(out, "fast"))
    assert [d for _, d in got] == datagrams
    ts = [t for t, _ in got]
    assert ts == sorted(ts)


def test_replay_realtime_sleeps_recorded_deltas(tmp_path):
    out = tmp_path / "r.bin"
    with open(out, "wb") as f:
        for t, d in [(10.0, b"a"), (10.5, b"b"), (12.0, b"c")]:
            f.write(struct.pack("<dH", t, len(d)) + d)
    clock = SimpleNamespace(t=0.0)
    slept = []

    def sleep(s):
        slept.append(round(s, 6))
        clock.t += s

    got = list(replay(out, "realtime", sleep=sleep, clock=lambda: clock.t))
    assert [t for t, _ in got] == [10.0, 10.5, 12.0]
    assert slept == [0.5, 1.5]


def test_replay_rejects_bad_mode(tmp_path):
    with pytest.raises(ValueError):
        list(replay(FIXTURE, "slow"))


# --- CLI ---------------------------------------------------------------------------------
def test_cli_arg_parsing():
    p = build_parser()
    a = p.parse_args(["live"])
    assert (a.cmd, a.port, a.orders, a.voice, a.no_voice, a.out) == (
        "live", 20777, False, "Luciana", False, "out")
    a = p.parse_args(["live", "--port", "20800", "--orders", "--no-voice", "--out", "x"])
    assert (a.port, a.orders, a.no_voice, a.out) == (20800, True, True, "x")
    a = p.parse_args(["replay", "f.bin"])
    assert (a.cmd, a.path, a.mode, a.orders, a.no_voice) == ("replay", "f.bin", "fast", False, False)
    a = p.parse_args(["replay", "f.bin", "--mode", "realtime", "--orders", "--no-voice"])
    assert (a.mode, a.orders, a.no_voice) == ("realtime", True, True)
    a = p.parse_args(["record", "--seconds", "5", "--out", "c.bin"])
    assert (a.cmd, a.port, a.seconds, a.out) == ("record", 20777, 5.0, "c.bin")
    with pytest.raises(SystemExit):
        p.parse_args(["replay", "f.bin", "--mode", "slow"])
    with pytest.raises(SystemExit):
        p.parse_args([])


def test_cli_replay_main_runs_fixture(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rc = app.main(["replay", str(FIXTURE), "--no-voice", "--out", str(tmp_path / "o")])
    assert rc == 0
    assert "pacotes" in capsys.readouterr().out


# --- fix round 1 ------------------------------------------------------------------
def test_state_warning_dropped_in_corner_is_spoken_after_it(tmp_path):
    """Tyres go hot at 310 m inside the 300-420 m corner and stay hot; the
    warning goes stale there but is re-armed and spoken later, outside."""
    sp = SpySpeaker()
    eng, _ = make_engineer(tmp_path, speaker=sp)
    c = Clock()
    start(eng, c)
    for lap in (1, 2, 3):
        drive_lap(eng, c, lap)
    corners = eng.corner_map.corners()
    tr = make_trace([(300.0, 400.0, 100.0, None)])
    for i, d in enumerate(tr.distance_m):
        hot = 120 if d >= 310 else 90
        eng.handle(c(0.2), lap_pkt(4, float(d)))
        eng.handle(c(0.2), telemetry_pkt(tr.speed_kph[i], tr.throttle[i], tr.brake[i],
                                         surface=hot))
    hot_spoken = [(t, d) for t, d in zip(sp.spoken, sp.at) if t.startswith("Pneu")]
    assert len(hot_spoken) == 4  # every wheel eventually
    for _, d in hot_spoken:
        assert not any(k.brake_start_m <= d < k.exit_m for k in corners)
    assert eng.stats["discarded"] > 0


def test_orders_off_gives_describe_where_an_order_would_be(tmp_path):
    for orders, kind, text in ((False, "describe", "Curva 1: freou 20 m cedo."),
                               (True, "order", "Melhor: freou aqui, freie 5 m mais tarde.")):
        events = []
        eng, sp = make_engineer(tmp_path, publish=events.append, orders_enabled=orders)
        c = Clock()
        start(eng, c)
        for lap in (1, 2, 3):
            drive_lap(eng, c, lap)
        drive_lap(eng, c, 4, brake_start=280.0)
        assert eng.engine.orders_enabled is orders
        assert sp.spoken == [text]
        assert [e["kind"] for e in events if e["type"] == "callout" and e["spoken"]] == [kind]


def test_key_change_mid_lap_taints_lap_in_progress(tmp_path):
    events = []
    eng, _ = make_engineer(tmp_path, publish=events.append)
    c = Clock()
    start(eng, c)
    tr = make_trace([(300.0, 400.0, 100.0, None)])
    for i, d in enumerate(tr.distance_m):
        if d == 1000.0:
            eng.handle(c(), setup_pkt(front_wing=31))
        eng.handle(c(), lap_pkt(1, float(d)))
        eng.handle(c(), telemetry_pkt(tr.speed_kph[i], tr.throttle[i], tr.brake[i]))
    first_sample(eng, c, 2)
    drive_lap(eng, c, 2)
    first_sample(eng, c, 3)
    laps = [e for e in events if e["type"] == "lap"]
    assert [(e["lap_num"], e["valid"]) for e in laps] == [(1, False), (2, True)]


def test_errors_logged_with_traceback_once_then_rate_limited(tmp_path, monkeypatch, caplog):
    import logging
    eng, _ = make_engineer(tmp_path)

    def boom(*a, **k):
        raise ValueError("bad")

    monkeypatch.setattr(app, "decode_car_telemetry", boom)
    with caplog.at_level(logging.WARNING, logger="engenheiro.app"):
        for i in range(5):
            eng.handle(1.0 + i, telemetry_pkt())
    recs = [r for r in caplog.records if r.name == "engenheiro.app"]
    assert len(recs) == 1 and recs[0].exc_info is not None
    assert eng.stats["errors"] == 5


def test_cli_help_says_references_are_in_memory_only():
    assert "memória" in build_parser().format_help()


# --- final review ---------------------------------------------------------------------
def test_state_phrase_held_without_corner_map_unless_straight(tmp_path):
    for kw, expect in (({}, True), ({"steer": 0.5}, False), ({"throttle": 0.5}, False),
                       ({"brake": 0.3}, False)):
        eng, sp = make_engineer(tmp_path)
        c = Clock()
        start(eng, c)
        assert not eng.corner_map.corners()
        eng.handle(c(), lap_pkt(1, 100.0))
        eng.handle(c(), telemetry_pkt(surface=120, **kw))
        assert bool(sp.spoken) is expect, kw


def test_no_phrase_started_while_braking(tmp_path):
    eng, sp = make_engineer(tmp_path)
    c = Clock()
    start(eng, c)
    eng.queue.push(Callout("state", "Pneu FL quente.", None, 1, 0.0), 0.0)
    eng.handle(c(), lap_pkt(1, 100.0))
    eng.handle(c(), telemetry_pkt(brake=0.2))
    assert sp.spoken == []
