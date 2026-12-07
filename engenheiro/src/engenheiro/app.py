"""Engineer: wires decoders, laps, corners, rules, speech and summary; CLI.

Packet loop contract: call Engineer.handle(now, data) for every datagram
(`now` = arrival time, or the recorded time in replay) and Engineer.tick(now)
when the socket is silent. handle() never raises: unknown/mis-sized packets
and decoder errors are counted in Engineer.stats and ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config as cfg
from .corners import Corner, CornerMap, corner_metrics
from .laps import BACKWARD_JUMP_M, STEP_M, LapRecorder, LapTrace, ReferenceStore, reference_key
from .packets import (CarDamage, CarStatus, CarTelemetry, LapData, Session, Setup,
                      decode_car_damage, decode_car_status, decode_car_telemetry,
                      decode_event, decode_lap_data, decode_session, decode_setup,
                      parse_packet)
from .rules import WHEELS, Callout, RuleEngine
from .speech import SpeechQueue
from .summary import build_payload, summarize

log = logging.getLogger(__name__)

GAP_S = 2.0                 # telemetry silence that clears the speech queue
SUMMARY_EVERY = 5           # valid laps between LLM summaries
TELEMETRY_PUBLISH_S = 0.2   # <= 5 telemetry events per second
STATS_PUBLISH_S = 1.0
WORKER_JOIN_S = 30.0

ID_SESSION, ID_LAP, ID_EVENT, ID_SETUP = 1, 2, 3, 5
ID_TELEMETRY, ID_STATUS, ID_DAMAGE, ID_HISTORY = 6, 7, 10, 11
ERROR_LOG_EVERY_S = 5.0     # repeated errors of one type: at most one log line per 5 s


class PrintSpeaker:
    """--no-voice speaker: prints the phrase, never busy."""

    def speak(self, text: str) -> None:
        print(f"[engenheiro] {text}", flush=True)

    def is_busy(self) -> bool:
        return False


class _SpeakerTap:
    """Wraps the real speaker to know when a phrase is actually spoken."""

    def __init__(self, inner, on_speak: Callable[[str], None]) -> None:
        self.inner = inner
        self._on_speak = on_speak

    def speak(self, text: str) -> None:
        self.inner.speak(text)
        self._on_speak(text)

    def is_busy(self) -> bool:
        return self.inner.is_busy()


class _LapTracker:
    """Current lap on the 5 m grid (for on_corner_exit) and corner position."""

    def __init__(self) -> None:
        self.lap_num: int | None = None
        self.reset([])

    def reset(self, corners: list[Corner]) -> None:
        self.bins: dict[int, tuple[float, float, float]] = {}
        self.last_d: float | None = None
        self.corners = sorted(corners, key=lambda c: c.brake_start_m)
        self.ptr = 0              # next corner not yet exited
        self.entered = False      # inside corners[ptr] (brake_start passed)
        self.positioned = False   # ptr aligned to the first sample of this lap

    def trace(self) -> LapTrace:
        ks = np.array(sorted(self.bins))
        vals = np.array([self.bins[k] for k in ks], dtype=float)
        grid = np.arange(int(ks[-1]) + 1)
        cols = []
        for i in range(3):
            col = np.interp(grid, ks, vals[:, i])
            col[grid < ks[0]] = np.nan  # never seen: unknown, not extrapolated
            cols.append(col)
        return LapTrace(grid * float(STEP_M), cols[0], cols[1], cols[2], 0, False)


def _corner_dict(c: Corner) -> dict:
    return {"number": c.number, "brake_start_m": c.brake_start_m, "apex_m": c.apex_m,
            "exit_m": c.exit_m, "min_speed_kph": c.min_speed_kph}


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


MAX_SPEED_POINTS = 200


def _downsample(trace: LapTrace) -> tuple[list[int], list[int]]:
    """Speed (km/h) by lap distance (m), at most MAX_SPEED_POINTS ints each."""
    sp = np.asarray(trace.speed_kph, dtype=float)
    ds = np.asarray(trace.distance_m, dtype=float)
    good = np.isfinite(sp) & np.isfinite(ds)  # unknown points are dropped, never faked
    sp, ds = sp[good], ds[good]
    n = len(sp)
    if n == 0:
        return [], []
    idx = np.unique(np.linspace(0, n - 1, min(n, MAX_SPEED_POINTS)).round().astype(int))
    sp, ds = sp[idx], ds[idx]
    return [int(round(v)) for v in sp], [int(round(v)) for v in ds]


class Engineer:
    def __init__(self, speaker, *, client=None, out_dir: Path = Path("out"),
                 orders_enabled: bool = cfg.ORDERS_ENABLED,
                 publish: Callable[[dict], None] | None = None,
                 on_summary: Callable[[str], None] | None = print,
                 on_spoken: Callable[[str], None] | None = None) -> None:
        self.out_dir = Path(out_dir)
        self._client = client
        self._publish_cb = publish
        self._on_summary = on_summary
        self._on_spoken = on_spoken
        self.queue = SpeechQueue(_SpeakerTap(speaker, self._spoken),
                                 on_discard=self._discarded)
        self.store = ReferenceStore()
        self.engine = RuleEngine(self.store, orders_enabled=orders_enabled)
        self._corner_maps: dict[int, CornerMap] = {}
        self.recorder = LapRecorder()
        self._tracker = _LapTracker()
        self.stats: dict[str, int] = {
            "packets": 0, "unknown": 0, "ignored": 0, "errors": 0, "gaps": 0,
            "pauses": 0, "flashbacks": 0, "laps": 0, "valid_laps": 0,
            "callouts": 0, "spoken": 0, "discarded": 0, "orders_dropped": 0, "summaries": 0,
            "publish_errors": 0,
        }
        self.key: tuple | None = None
        self.session: Session | None = None
        self.setup: Setup | None = None
        self.telemetry: CarTelemetry | None = None
        self.lap: LapData | None = None
        self.status: CarStatus | None = None
        self.damage: CarDamage | None = None
        self._uid: int | None = None
        self._laps: list[LapTrace] = []        # closed laps for the current key
        self._summarized_valid = 0             # valid count at the last summary
        self._last_tel_now: float | None = None
        self._gap_cleared = False
        self._pending: Callout | None = None   # callout being handed to tick()
        self._last_callout: dict | None = None
        self._last_summary: str | None = None
        self._last_tel_pub = -math.inf
        self._last_stats_pub = -math.inf
        self._now = 0.0
        self._workers: list[threading.Thread] = []
        self._err_log: dict[tuple[str, str], tuple[float, int]] = {}

    @property
    def orders_enabled(self) -> bool:
        return self.engine.orders_enabled

    @orders_enabled.setter
    def orders_enabled(self, value: bool) -> None:
        self.engine.orders_enabled = value

    # --- public API ----------------------------------------------------------
    @property
    def corner_map(self) -> CornerMap:
        tid = self.session.track_id if self.session is not None else -1
        return self._corner_maps.setdefault(tid, CornerMap())

    def handle(self, now: float, data: bytes) -> None:
        self.stats["packets"] += 1
        self._now = now
        where = "parse"
        try:
            parsed = parse_packet(data)
            if parsed is None:
                self.stats["unknown"] += 1
                return
            header, body = parsed
            where = f"packet {header.packet_id}"
            self._route(now, header, body)
        except Exception as exc:  # one bad packet never kills the loop
            self.stats["errors"] += 1
            self._log_error(where, exc)

    def tick(self, now: float) -> None:
        """Socket timeout: detect a telemetry gap even without packets."""
        try:
            self._check_gap(now)
        except Exception as exc:
            self.stats["errors"] += 1
            self._log_error("tick", exc)

    def snapshot(self) -> dict:
        s, t, lap = self.session, self.telemetry, self.lap
        return {
            "track_id": s.track_id if s else None,
            "track_length_m": s.track_length_m if s else None,
            "session_type": s.session_type if s else None,
            "weather": s.weather if s else None,
            "paused": bool(s.game_paused) if s else False,
            "speed_kph": t.speed_kph if t else None,
            "throttle": _num(t.throttle) if t else None,
            "brake": _num(t.brake) if t else None,
            "gear": t.gear if t else None,
            "lap_distance_m": _num(lap.lap_distance) if lap else None,
            "lap_num": lap.lap_num if lap else None,
            "valid_laps_for_key": self.store.valid_count(self.key) if self.key else 0,
            "corners": [_corner_dict(c) for c in self.corner_map.corners()],
            "last_callout": self._last_callout,
            "last_summary": self._last_summary,
            "orders_enabled": self.orders_enabled,
            "stats": dict(self.stats),
            "t": self._now,
        }

    def join_workers(self, timeout: float | None = None) -> None:
        for th in list(self._workers):
            th.join(timeout)
        self._workers = [th for th in self._workers if th.is_alive()]

    def finish(self) -> None:
        """End of run (Ctrl+C / end of replay): flush a final summary if there
        are valid laps not summarized yet, then wait for the workers."""
        try:
            self._maybe_final_summary("finish")
        finally:
            self.join_workers(WORKER_JOIN_S)

    # --- routing -------------------------------------------------------------
    def _route(self, now: float, h, body: bytes) -> None:
        pid = h.packet_id
        if pid == ID_EVENT:  # no car index needed (pre-session index-0 quirk)
            self._on_event(now, decode_event(body))
            return
        if self._uid is not None and h.session_uid not in (0, self._uid):
            self._new_session()
        if h.session_uid:
            self._uid = h.session_uid
        car = h.player_car_index
        if pid == ID_SESSION:
            self._on_session(now, decode_session(body))
        elif pid == ID_LAP:
            self.lap = decode_lap_data(body, car)
        elif pid == ID_SETUP:
            self.setup = decode_setup(body, car)
            self._update_key()
        elif pid == ID_TELEMETRY:
            self._on_telemetry(now, decode_car_telemetry(body, car))
        elif pid == ID_STATUS:
            self.status = decode_car_status(body, car)
            self._emit(self.engine.on_state(None, self.status, None, now), now)
        elif pid == ID_DAMAGE:
            self.damage = decode_car_damage(body, car)
            self._emit(self.engine.on_state(None, None, self.damage, now), now)
        else:  # 11 session history and everything else: not used (yet)
            self.stats["ignored"] += 1

    def _on_event(self, now: float, code: str) -> None:
        if code == "FLBK":
            self.stats["flashbacks"] += 1
            self.recorder.on_event(code)
            self.engine.on_event(code)
            self.queue.clear()
            self._tracker.reset(self.corner_map.corners())
        elif code == "RDFL":
            self.engine.on_event(code)
            self.queue.clear()
        elif code == "SSTA":
            self.engine.on_event(code)
            self._new_session()
        elif code == "SEND":
            self.queue.clear()
            self._maybe_final_summary("SEND")

    def _new_session(self) -> None:
        """Per-session state only: references, corner maps and laps survive
        (they are per track/setup/weather)."""
        self.recorder = LapRecorder()
        self._tracker = _LapTracker()
        self.lap = None
        self.queue.clear()
        self.queue.new_lap()
        self._publish_reference()

    def _on_session(self, now: float, s: Session) -> None:
        prev = self.session
        self.session = s
        if s.game_paused:
            if prev is None or not prev.game_paused:
                self.stats["pauses"] += 1
            self.queue.clear()
        self._update_key()
        if prev is None or (prev.track_id, prev.track_length_m, prev.session_type,
                            prev.weather, prev.game_paused) != (
                s.track_id, s.track_length_m, s.session_type, s.weather, s.game_paused):
            self._publish({"type": "session", "track_id": s.track_id,
                           "track_length_m": s.track_length_m,
                           "session_type": s.session_type, "weather": s.weather,
                           "paused": bool(s.game_paused)})

    def _log_error(self, where: str, exc: Exception) -> None:
        """Traceback the first time an exception type shows up in a handler;
        repeats are counted and logged at most once per ERROR_LOG_EVERY_S."""
        k = (where, type(exc).__name__)
        wall = time.monotonic()
        last = self._err_log.get(k)
        if last is None:
            self._err_log[k] = (wall, 0)
            log.exception("%s failed (%s)", where, type(exc).__name__)
            return
        t, suppressed = last
        if wall - t >= ERROR_LOG_EVERY_S:
            self._err_log[k] = (wall, 0)
            log.warning("%s failed again (%s: %s), %d similar suppressed",
                        where, type(exc).__name__, exc, suppressed)
        else:
            self._err_log[k] = (t, suppressed + 1)

    def _update_key(self) -> None:
        if self.session is None or self.setup is None:
            return
        key = reference_key(self.session, self.setup)
        if key != self.key:
            if self.key is not None:
                self.recorder.mark_dirty()  # lap in progress mixes two keys
            self.key = key
            self._publish_reference()
            self.engine.set_reference_key(key)
            self._laps = []
            self._summarized_valid = 0
            self.queue.clear()

    def _publish_reference(self) -> None:
        """Track/setup/session changed: dashboards drop best/laps/corners and relearn."""
        try:
            short = hashlib.sha1(repr(self.key).encode()).hexdigest()[:8] if self.key else None
            self._publish({"type": "reference", "key": short,
                           "corners": [_corner_dict(c) for c in self.corner_map.corners()]})
        except Exception as exc:
            log.debug("reference publish failed (%s)", type(exc).__name__)

    def _publish_car(self, tel: CarTelemetry) -> None:
        try:
            fuel = self.status.fuel_remaining_laps if self.status else None
            wear = list(self.damage.tyre_wear) if self.damage else None
            self._publish({"type": "car", "wheels": list(WHEELS), "fuel_remaining_laps": _num(fuel),
                           "tyre_wear": wear, "tyre_surface": list(tel.tyre_surface),
                           "brake_temps": list(tel.brake_temps)})
        except Exception as exc:
            log.debug("car publish failed (%s)", type(exc).__name__)

    def _check_gap(self, now: float) -> None:
        if self._last_tel_now is not None and not self._gap_cleared \
                and now - self._last_tel_now > GAP_S:
            self.queue.clear()
            self.stats["gaps"] += 1
            self._gap_cleared = True

    def _on_telemetry(self, now: float, tel: CarTelemetry) -> None:
        self._check_gap(now)
        self._last_tel_now = now
        self._gap_cleared = False
        self.telemetry = tel
        lap, s, st = self.lap, self.session, self.setup
        in_corner = False
        if lap is not None:
            self.engine.set_lap_state(lap.pit_status, lap.lap_invalid)
        if lap is not None and s is not None and st is not None and self.key is not None:
            closed = self.recorder.feed(tel, lap, s, st)
            if closed is not None:
                self._on_lap_closed(closed, lap.lap_num - 1)
            in_corner = self._track(now, tel, lap)
        self._emit(self.engine.on_state(tel, None, None, now), now)
        paused = s is not None and s.game_paused
        if not paused and not in_corner and tel.brake <= 0.05:  # never speak inside a corner / braking
            self._pending = self.queue.queued
            self.queue.tick(now)
            self._pending = None
        if now - self._last_tel_pub >= TELEMETRY_PUBLISH_S:
            self._last_tel_pub = now
            self._publish({"type": "telemetry", "speed_kph": tel.speed_kph,
                           "throttle": _num(tel.throttle), "brake": _num(tel.brake),
                           "gear": tel.gear,
                           "lap_distance_m": _num(lap.lap_distance) if lap else None,
                           "lap_num": lap.lap_num if lap else None})
        if now - self._last_stats_pub >= STATS_PUBLISH_S:
            self._last_stats_pub = now
            self._publish_car(tel)
            self._publish({"type": "stats", **self.stats,
                           "orders_enabled": self.orders_enabled})

    # --- laps and corners ----------------------------------------------------
    def _on_lap_closed(self, trace: LapTrace, lap_num: int) -> None:
        key = self.key
        cmap = self.corner_map
        before = cmap.corners()
        self.store.add(key, trace)
        cmap.update(trace)
        self.engine.on_lap_closed(trace, trace.valid)
        self.queue.new_lap()
        self._laps.append(trace)
        self.stats["laps"] += 1
        corners = cmap.corners()
        times = {str(n): m.corner_time_ms for n, m in corner_metrics(trace, corners).items()}
        speed, speed_dist = _downsample(trace)
        self._publish({"type": "lap", "lap_num": lap_num, "time_ms": int(trace.time_ms),
                       "valid": bool(trace.valid), "corner_times": times,
                       "speed": speed, "speed_dist": speed_dist})
        if corners != before:
            self._publish({"type": "corners", "corners": [_corner_dict(c) for c in corners]})
        if trace.valid:
            self.stats["valid_laps"] += 1
            n_valid = sum(1 for t in self._laps if t.valid)
            if n_valid % SUMMARY_EVERY == 0:
                self._start_summary(f"{n_valid} valid laps")

    def _track(self, now: float, tel: CarTelemetry, lap: LapData) -> bool:
        """Follow the car along the lap's corners; return True if inside one."""
        tr = self._tracker
        d = lap.lap_distance
        if d < 0:
            return False
        if tr.lap_num is None or lap.lap_num != tr.lap_num or (
                tr.last_d is not None and d < tr.last_d - BACKWARD_JUMP_M):
            if tr.lap_num is not None and lap.lap_num > tr.lap_num:
                self.queue.new_lap()
            tr.reset(self.corner_map.corners())
            tr.lap_num = lap.lap_num
        if not tr.positioned:  # joined mid-lap: skip corners already behind
            while tr.ptr < len(tr.corners) and d >= tr.corners[tr.ptr].exit_m:
                tr.ptr += 1
            tr.positioned = True
        tr.bins[int(d // STEP_M)] = (tel.speed_kph, tel.brake, tel.throttle)
        tr.last_d = d
        while tr.ptr < len(tr.corners) and d >= tr.corners[tr.ptr].exit_m:
            c = tr.corners[tr.ptr]
            tr.ptr += 1
            tr.entered = False
            out = self.engine.on_corner_exit(c, tr.trace(), now)
            if out is not None:
                self._emit([out], now)
        if tr.ptr < len(tr.corners):
            c = tr.corners[tr.ptr]
            if d >= c.brake_start_m:
                if not tr.entered:
                    tr.entered = True
                    self.queue.clear()  # another corner starts
                return True
        return False

    # --- callouts ------------------------------------------------------------
    def _emit(self, callouts: list[Callout], now: float) -> None:
        for c in callouts:
            self.stats["callouts"] += 1
            ev = {"type": "callout", "kind": c.kind, "text": c.text, "corner": c.corner,
                  "spoken": False, "t": now}
            if c.kind == "order" and not self.orders_enabled:
                self.stats["orders_dropped"] += 1
                log.info("order dropped (orders disabled): %s", c.text)
                self._publish({**ev, "dropped": "orders_disabled"})
                continue
            if c.kind == "state" and not self._state_ok():
                self._discarded(c, "hard_driving")  # drop (re-armed), never queued
                continue
            self._publish(ev)
            self.queue.push(c, now)

    def _state_ok(self) -> bool:
        """Before any corner map exists in_corner is unknowable: only let state
        phrases through on a clear straight (full throttle, no steering/brake)."""
        if self.corner_map.corners():
            return True
        t = self.telemetry
        if t is None:
            return False
        return t.throttle >= 0.9 and abs(t.steer) < 0.1 and t.brake == 0

    def _discarded(self, callout: Callout, reason: str) -> None:
        """A queued callout was dropped unspoken: a state warning is re-armed
        so it can fire again (after its cool-down) while still over the limit."""
        self.stats["discarded"] += 1
        if callout.kind == "state" and callout.key is not None:
            self.engine.rearm(callout.key)

    def _spoken(self, text: str) -> None:
        self.stats["spoken"] += 1
        c = self._pending
        ev = {"type": "callout", "kind": c.kind if c else None, "text": text,
              "corner": c.corner if c else None, "spoken": True, "t": self._now}
        self._last_callout = ev
        self._publish(ev)
        if self._on_spoken is not None:
            try:
                self._on_spoken(text)
            except Exception:
                log.warning("on_spoken callback failed")

    def _publish(self, event: dict) -> None:
        if self._publish_cb is None:
            return
        try:
            self._publish_cb(event)
        except Exception as exc:
            self.stats["publish_errors"] += 1
            log.debug("publish failed (%s)", type(exc).__name__)

    # --- summary -------------------------------------------------------------
    def _maybe_final_summary(self, reason: str) -> None:
        n_valid = sum(1 for t in self._laps if t.valid)
        if n_valid > 0 and n_valid != self._summarized_valid:
            self._start_summary(reason)

    def _start_summary(self, reason: str) -> None:
        try:
            self._summarized_valid = sum(1 for t in self._laps if t.valid)
            dmg = self.damage or CarDamage((0.0,) * 4, (0,) * 4, (0,) * 4, (0,) * 4, (0,) * 18)
            payload = build_payload(list(self._laps), self.corner_map, dmg)
            if self.damage is None:
                payload["tyre_wear_pct"] = None
        except Exception as exc:
            self.stats["errors"] += 1
            log.warning("summary payload failed (%s)", type(exc).__name__)
            return
        self.stats["summaries"] += 1
        th = threading.Thread(target=self._summary_worker, args=(payload, reason),
                              name="engenheiro-summary", daemon=True)
        self._workers.append(th)
        th.start()

    def _summary_worker(self, payload: dict, reason: str) -> None:
        try:
            text = summarize(payload, client=self._client, out_dir=self.out_dir)
            if text is None:
                log.info("summary (%s): no LLM text, payload saved in %s", reason, self.out_dir)
                self._publish({"type": "summary", "text": None})
                return
            self._last_summary = text
            try:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                (self.out_dir / f"summary_{ts}.txt").write_text(text, encoding="utf-8")
            except OSError as exc:
                log.warning("could not save summary text (%s)", type(exc).__name__)
            if self._on_summary is not None:
                self._on_summary(text)
            self._publish({"type": "summary", "text": text})
        except Exception as exc:
            log.warning("summary worker failed (%s)", type(exc).__name__)


# --- CLI ------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="engenheiro", description="Engenheiro de corrida para o F1 25",
        epilog="Nota: as referências (melhores voltas, mapa de curvas) ficam só na "
               "memória e não são salvas entre execuções.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--orders", action="store_true",
                        help="liga ordens ('freie mais tarde'); desligadas por padrão")
        sp.add_argument("--voice", default="Luciana", help="voz do macOS (say -v)")
        sp.add_argument("--no-voice", action="store_true",
                        help="sem áudio: imprime as frases no terminal")
        sp.add_argument("--out", default="out", help="pasta dos resumos")
        sp.add_argument("--web", nargs="?", const=8765, type=int, default=None, metavar="PORT",
                        help="painel web local (padrão 8765)")
        sp.add_argument("--web-host", default="127.0.0.1",
                        help="endereço do painel (0.0.0.0 expõe na rede, sem autenticação)")

    live = sub.add_parser("live", help="escuta o jogo ao vivo")
    live.add_argument("--port", type=int, default=20777)
    common(live)
    rep = sub.add_parser("replay", help="reproduz uma captura .bin")
    rep.add_argument("path")
    rep.add_argument("--mode", choices=("fast", "realtime"), default="fast")
    common(rep)
    rec = sub.add_parser("record", help="grava pacotes UDP num .bin")
    rec.add_argument("--port", type=int, default=20777)
    rec.add_argument("--seconds", type=float, default=60.0)
    rec.add_argument("--out", default="captura.bin")
    return p


def _start_web(a):
    """Returns (hub, server) or (None, None) when --web was not given."""
    if getattr(a, "web", None) is None:
        return None, None
    from .web import StateHub, start_in_thread
    hub = StateHub()
    srv = start_in_thread(hub, a.web, a.web_host)
    host, port = srv.server_address[:2]
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    print(f"Painel web: http://{shown}:{port}/", flush=True)
    if a.web_host not in ("127.0.0.1", "localhost", "::1"):
        print("AVISO: o painel não tem autenticação e está acessível na rede.", flush=True)
    return hub, srv


def _make_engineer(a, hub=None) -> Engineer:
    if a.no_voice:
        speaker, on_spoken = PrintSpeaker(), None
    else:
        from .speech import MacSpeaker
        speaker = MacSpeaker(voice=a.voice)
        on_spoken = lambda t: print(f"[engenheiro] {t}", flush=True)  # noqa: E731
    return Engineer(speaker, out_dir=Path(a.out), orders_enabled=a.orders,
                    on_spoken=on_spoken, publish=hub.publish if hub else None,
                    on_summary=lambda t: print(f"\n=== Resumo ===\n{t}\n", flush=True))


def _report(eng: Engineer) -> None:
    s = eng.stats
    print(f"{s['packets']} pacotes, {s['unknown']} desconhecidos, {s['errors']} erros, "
          f"{s['laps']} voltas ({s['valid_laps']} válidas), {s['spoken']} falas, "
          f"{s['orders_dropped']} ordens descartadas.", flush=True)


def main(argv: list[str] | None = None) -> int:
    from .transport import record, replay, udp_packets
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if a.cmd == "record":
        print(f"Gravando UDP na porta {a.port} por {a.seconds:.0f} s em {a.out} (Ctrl+C para parar)")
        try:
            n = record(a.port, a.seconds, Path(a.out))
            print(f"{n} pacotes gravados em {a.out}")
        except KeyboardInterrupt:
            print("\nInterrompido.")
        return 0
    hub, srv = _start_web(a)
    eng = _make_engineer(a, hub)
    try:
        if a.cmd == "live":
            print(f"Escutando UDP na porta {a.port} (ordens {'ligadas' if a.orders else 'desligadas'}). "
                  "Ctrl+C para sair.", flush=True)
            for now, data in udp_packets(a.port, heartbeat=True):
                if data is None:
                    eng.tick(now)
                else:
                    eng.handle(now, data)
        else:
            for now, data in replay(Path(a.path), a.mode):
                eng.handle(now, data)
            if srv is not None:  # keep the dashboard up after the replay ends
                eng.join_workers(WORKER_JOIN_S)
                print("Replay terminou; painel ativo. Ctrl+C para sair.", flush=True)
                while True:
                    time.sleep(3600)
    except KeyboardInterrupt:
        print("\nEncerrando...", flush=True)
    finally:
        eng.finish()
        _report(eng)
        if srv is not None:
            srv.shutdown()
            srv.server_close()
    return 0
