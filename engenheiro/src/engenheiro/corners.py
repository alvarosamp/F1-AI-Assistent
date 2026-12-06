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
        lo = int(round(c.brake_start_m / STEP_M))
        hi = int(round(c.exit_m / STEP_M))
        v = np.maximum(trace.speed_kph[lo:hi + 1], 1.0)
        t_ms = float(np.sum(STEP_M / (v / 3.6))) * 1000.0
        out[c.number] = CornerMetrics(c.number, c.brake_start_m,
                                      float(trace.speed_kph[hi]), int(round(t_ms)))
    return out


class CornerMap:
    """Learns corners from valid laps.

    corners() returns the latest valid lap's corners. Numbering: the oldest
    valid lap is the numbering authority. If the latest lap has the same
    corner count as that reference, each corner takes the number of the
    reference corner whose brake_start_m is within 60 m (unmatched -> fall back
    to renumbering). If the count differs, corners are renumbered 1..n by
    distance. In-memory only.
    """

    def __init__(self) -> None:
        self._ref: list[Corner] = []
        self._latest: list[Corner] = []

    def update(self, trace: LapTrace) -> None:
        if not trace.valid:
            return
        found = detect_corners(trace)
        if not found:
            return
        if not self._ref:
            self._ref = found
        self._latest = self._number(found)

    def _number(self, found: list[Corner]) -> list[Corner]:
        if len(found) == len(self._ref):
            nums = []
            for c, r in zip(found, self._ref):
                if abs(c.brake_start_m - r.brake_start_m) > MATCH_M:
                    break
                nums.append(r.number)
            else:
                return [replace(c, number=k) for c, k in zip(found, nums)]
        return [replace(c, number=i + 1) for i, c in enumerate(found)]

    def corners(self) -> list[Corner]:
        return list(self._latest)
