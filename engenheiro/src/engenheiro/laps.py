"""Lap recorder (5 m grid) and per-track/setup/weather reference store."""
from __future__ import annotations

import hashlib
import math
from dataclasses import astuple, fields, dataclass

import numpy as np

from .packets import CarTelemetry, LapData, Session, Setup

STEP_M = 5
BACKWARD_JUMP_M = 50      # larger backward jump in lap_distance => discard lap
EDGE_TOL_M = 100          # a lap must start/end within this of the line
HEAVY_DELTA_MS = 1000     # gap to car in front below this = heavy traffic
HEAVY_FRACTION = 0.25
# Weather >= 3 counts as wet (convention from earlier game versions;
# NOT confirmed for F1 25).
WET_FROM = 3


@dataclass
class LapTrace:
    distance_m: np.ndarray
    speed_kph: np.ndarray
    brake: np.ndarray
    throttle: np.ndarray
    time_ms: int
    valid: bool


class LapRecorder:
    def __init__(self) -> None:
        self._lap_num: int | None = None
        self._dirty = False
        self._reset()

    def _reset(self) -> None:
        self._bins: dict[int, tuple[float, float, float]] = {}
        self._first = None
        self._last = None
        self._samples = 0
        self._heavy = 0
        self._bad = False

    def mark_dirty(self) -> None:
        """Taint the lap in progress (e.g. setup/track key changed mid-lap):
        it closes as invalid and never enters learning."""
        self._dirty = True

    def on_event(self, code: str) -> None:
        if code == "FLBK":
            # _lap_num is kept: the next record tells us which lap we rewound to.
            self._reset()
            self._dirty = True  # rewound laps never enter learning

    def feed(self, telemetry: CarTelemetry, lap: LapData, session: Session,
             setup: Setup) -> LapTrace | None:
        d = lap.lap_distance
        if d < 0:  # outlap / before the line (e.g. -203 m)
            return None
        closed = None
        if self._lap_num is not None and lap.lap_num > self._lap_num:
            closed = self._close(lap.last_lap_ms, session)
            self._reset()
            self._dirty = False
        elif self._last is not None and (
                d < self._last - BACKWARD_JUMP_M
                or (self._lap_num is not None and lap.lap_num < self._lap_num)):
            self._reset()  # flashback / restart: drop lap in progress
            self._dirty = True
        self._lap_num = lap.lap_num

        k = int(d // STEP_M)
        self._bins[k] = (telemetry.speed_kph, telemetry.brake, telemetry.throttle)
        if self._first is None:
            self._first = d
        self._last = d
        self._samples += 1
        if lap.lap_invalid or lap.pit_status != 0:
            self._bad = True
        # delta_front 0 = no car ahead (leader), so not traffic.
        delta = lap.delta_front_min * 60000 + lap.delta_front_ms
        if 0 < delta < HEAVY_DELTA_MS:
            self._heavy += 1
        return closed

    def _close(self, time_ms: int, session: Session) -> LapTrace | None:
        n = math.ceil(session.track_length_m / STEP_M)
        if (self._first is None or self._first > EDGE_TOL_M
                or self._last < session.track_length_m - EDGE_TOL_M):
            return None  # incomplete lap (joined mid-lap / after flashback)
        ks = np.array(sorted(k for k in self._bins if k < n))
        vals = np.array([self._bins[k] for k in ks], dtype=float)
        grid = np.arange(n)
        cols = [np.interp(grid, ks, vals[:, i]) for i in range(3)]
        valid = (not self._bad and not self._dirty and time_ms > 0
                 and self._heavy <= HEAVY_FRACTION * self._samples)
        return LapTrace(grid * float(STEP_M), cols[0], cols[1], cols[2],
                        int(time_ms), valid)


def reference_key(session: Session, setup: Setup) -> tuple:
    # fuel_load changes every session and is not a tuning choice: excluded.
    items = tuple(v for f, v in zip(fields(setup), astuple(setup))
                  if f.name != "fuel_load")
    digest = hashlib.sha1(repr(items).encode()).hexdigest()[:16]
    return (session.track_id, digest, "wet" if session.weather >= WET_FROM else "dry")


class ReferenceStore:
    def __init__(self) -> None:
        self._laps: dict[tuple, list[LapTrace]] = {}

    def add(self, key: tuple, trace: LapTrace) -> None:
        if trace.valid:
            self._laps.setdefault(key, []).append(trace)

    def best(self, key: tuple) -> LapTrace | None:
        laps = self._laps.get(key)
        return min(laps, key=lambda t: t.time_ms) if laps else None

    def valid_count(self, key: tuple) -> int:
        return len(self._laps.get(key, []))
