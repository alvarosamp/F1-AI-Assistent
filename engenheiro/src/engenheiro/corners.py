"""Corner detection on a lap trace and a learned, stably numbered corner map."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .laps import STEP_M, LapTrace

MATCH_M = 60.0          # brake_start tolerance to match the same corner across laps
EXIT_THROTTLE = 0.9     # throttle at which the car is considered "out" of the corner
EXIT_RECOVERY = 0.8     # ...or this fraction of the entry-to-apex speed drop recovered


@dataclass
class Corner:
    number: int
    brake_start_m: float
    apex_m: float
    exit_m: float
    min_speed_kph: float


@dataclass
class CornerMetrics:
    number: int
    brake_start_m: float
    exit_speed_kph: float
    corner_time_ms: int


def detect_corners(trace: LapTrace, brake_on: float = 0.30,
                   min_drop_kph: float = 20.0,
                   merge_gap_m: float = 40.0) -> list[Corner]:
    """Find corners: braking zones followed by a real speed drop to a local minimum.

    - A brake zone is a run of bins with brake >= brake_on. Lifting without
      braking never forms a zone, so it is never a corner.
    - Two zones closer than merge_gap_m are merged into one corner only when
      the speed does NOT recover between them (the max speed in the gap stays
      less than min_drop_kph above the speed at the end of the first zone).
      If it recovers by >= min_drop_kph there is a clear local max between two
      minima, so they stay two corners (a chicane).
    - The apex is the local speed minimum at/after the end of the zone (speed
      is followed while it keeps falling, up to the next zone).
    - The exit is the first bin after the apex where throttle >= 0.9 or speed
      has recovered 80% of the entry-to-apex drop, whichever comes first
      (never past the next brake zone).
    - Zones whose drop (speed at brake start minus apex speed) is below
      min_drop_kph are discarded (high-speed dabs on the brakes).
    """
    v, b, th = trace.speed_kph, trace.brake, trace.throttle
    n = len(v)
    zones: list[list[int]] = []
    i = 0
    while i < n:
        if b[i] >= brake_on:
            j = i
            while j + 1 < n and b[j + 1] >= brake_on:
                j += 1
            zones.append([i, j])
            i = j + 1
        else:
            i += 1

    merged: list[list[int]] = []
    for z in zones:
        if merged:
            p = merged[-1]
            gap_m = (z[0] - p[1]) * STEP_M
            recovery = v[p[1]:z[0] + 1].max() - v[p[1]]
            if gap_m < merge_gap_m and recovery < min_drop_kph:
                p[1] = z[1]
                continue
        merged.append(z)

    corners: list[Corner] = []
    for k, (s, e) in enumerate(merged):
        limit = merged[k + 1][0] if k + 1 < len(merged) else n - 1
        a = e
        while a + 1 <= limit and v[a + 1] <= v[a]:
            a += 1
        if not (np.isfinite(v[s]) and np.isfinite(v[a])):
            continue
        if v[s] - v[a] < min_drop_kph:
            continue
        target = v[a] + EXIT_RECOVERY * (v[s] - v[a])
        x = a + 1
        while x < limit and th[x] < EXIT_THROTTLE and v[x] < target:
            x += 1
        x = min(x, limit)
        corners.append(Corner(len(corners) + 1, float(trace.distance_m[s]),
                              float(trace.distance_m[a]), float(trace.distance_m[x]),
                              float(v[a])))
    return corners


def corner_metrics(trace: LapTrace, corners: list[Corner]) -> dict[int, CornerMetrics]:
    """Per-corner metrics. corner_time_ms is an ESTIMATE: sum of 5 m / v over
    the bins from brake_start to exit (v floored at 1 km/h)."""
    out: dict[int, CornerMetrics] = {}
    for c in corners:
        lo = int(np.searchsorted(trace.distance_m, c.brake_start_m))
        hi = int(np.searchsorted(trace.distance_m, c.exit_m))
        v = np.maximum(trace.speed_kph[lo:hi + 1], 1.0)
        t_ms = float(np.sum(STEP_M / (v / 3.6))) * 1000.0
        out[c.number] = CornerMetrics(c.number, c.brake_start_m,
                                      float(trace.speed_kph[hi]), int(round(t_ms)))
    return out


class CornerMap:
    """Learns corners from valid laps with stable numbers.

    The reference set starts as the corners of the OLDEST valid lap (numbering
    authority). On every update each detected corner is associated to the
    reference corners by brake_start_m: nearest-first greedy, one-to-one,
    within 60 m (same path whatever the count). Matched corners keep the
    reference number. Unmatched corners get a NEW number (largest ever used
    + 1, numbers are never reused) and are added to the reference set so they
    keep that number in later laps. Reference corners absent from a lap are
    simply missing from that lap's result. corners() returns the latest lap's
    corners sorted by distance. In-memory only.
    """

    def __init__(self) -> None:
        self._ref: list[Corner] = []
        self._max = 0
        self._latest: list[Corner] = []

    def update(self, trace: LapTrace) -> None:
        if not trace.valid:
            return
        found = detect_corners(trace)
        if not found:
            return
        if not self._ref:
            self._ref = list(found)
            self._max = len(found)
            self._latest = list(found)
            return
        pairs = sorted(
            (abs(c.brake_start_m - r.brake_start_m), i, j)
            for i, c in enumerate(found) for j, r in enumerate(self._ref)
            if abs(c.brake_start_m - r.brake_start_m) <= MATCH_M)
        num: dict[int, int] = {}
        used: set[int] = set()
        for _, i, j in pairs:
            if i not in num and j not in used:
                num[i] = self._ref[j].number
                used.add(j)
        out = []
        for i, c in enumerate(found):
            if i not in num:
                self._max += 1
                num[i] = self._max
                self._ref.append(replace(c, number=self._max))
            out.append(replace(c, number=num[i]))
        self._latest = sorted(out, key=lambda c: c.brake_start_m)

    def corners(self) -> list[Corner]:
        return list(self._latest)
