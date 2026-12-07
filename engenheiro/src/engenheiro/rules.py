"""Rule engine: describe / order / state callouts (pt-BR, no LLM).

Wiring expected from the caller:
- set_reference_key(key) whenever reference_key(session, setup) is known or
  changes; a new key resets the lap history and order state, and the engine
  is silent about corners until the store has ORDER_MIN_PROOF_LAPS valid laps
  for that key.
- on_lap_closed(trace, valid) for every closed lap (after store.add). Valid
  traces are KEPT (last PROOF_WINDOW_LAPS); nothing is pre-measured per corner.
- on_corner_exit(corner, partial_lap, now) when the car passes corner.exit_m
  (corner from CornerMap.corners(); partial_lap on the same 5 m grid).
- on_state(telemetry, status, damage, now) on each state tick (any arg may be
  None if that packet has not arrived yet).
- on_event(code) for event packets ("RDFL" blocks orders, "SSTA" clears it).

All laps compared at a corner (current, reference, history) are timed over ONE
shared stretch chosen at decision time: from the earliest brake onset among
them to corner.exit_m. Timing each lap from its own brake point would hide
the time lost by braking later and overshooting.
All those laps must also split their braking the same way (same earlier
runs dropped as another corner); otherwise no brake point is compared
(last_block_reason "inconsistent brake structure").

Orders are only "brake later" and only under all safety rules (see
_order_request). Unknown damage state (no CarDamage seen yet) blocks orders.
Whenever an order is suppressed, last_block_reason says why (for logging).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from . import config as cfg
from .corners import EXIT_THROTTLE, Corner
from .laps import STEP_M, LapTrace, ReferenceStore
from .packets import CarDamage, CarStatus, CarTelemetry

WHEELS = ("RL", "RR", "FL", "FR")  # order of the 4-wheel arrays in the packets
# CarDamage.components indices that are real damage/faults. 10-15 are
# power-unit WEAR, which grows in normal use and is not damage.
DAMAGE_COMPONENTS = {
    0: "front_left_wing", 1: "front_right_wing", 2: "rear_wing", 3: "floor",
    4: "diffuser", 5: "sidepod", 6: "drs_fault", 7: "ers_fault",
    8: "gearbox", 9: "engine", 16: "engine_blown", 17: "engine_seized",
}

PRIORITY_STATE = 1
PRIORITY_ORDER = 2
PRIORITY_DESCRIBE = 3


@dataclass
class Callout:
    kind: Literal["describe", "order", "state"]
    text: str
    corner: int | None
    priority: int  # lower number = more urgent
    created_at: float
    # State callouts: the warning's key, for RuleEngine.rearm() when the
    # callout is discarded unspoken. None for corner callouts.
    key: tuple | None = field(default=None, compare=False)


def _brake_point(trace: LapTrace, corner: Corner) -> float | None:
    return _brake_analysis(trace, corner)[0]


def _brake_analysis(trace: LapTrace, corner: Corner
                    ) -> tuple[float | None, tuple[float, ...] | None]:
    """(brake point, dropped) for THIS corner. The brake point is the onset
    of the corner's single brake application, or None when it cannot be told
    for sure (None means: no order). `dropped` holds the window-clipped
    onsets of the earlier runs dropped as another corner (rule below), or
    None when the brake structure is unknown (trace short of the apex, or a
    NaN brake bin in W).

    W = [bs - BRAKE_SEARCH_M, apex_m], bs = corner.brake_start_m. Split the
    braking (brake >= BRAKE_ON) inside W into contiguous runs.
    - An earlier run is clearly separate (another corner, e.g. a chicane)
      and is dropped only if: it ends before bs - BRAKE_SEPARATE_GAP_M,
      throttle >= EXIT_THROTTLE at some bin between it and the next run, and
      that next run is already on at bs (starts at or before bs).
    - Exactly one run must then remain, with a true off->on onset (not on
      at the window start, not at the trace start) in
      [bs - BRAKE_SEARCH_M, bs + BRAKE_LATE_SEARCH_M]. Its onset is the
      brake point. Two runs (dab then re-brake, lift and re-apply, release
      and re-brake before the apex), no run, or a trace not reaching the
      apex -> None. A NaN brake bin inside W -> None (unknown).
    """
    d, b, th = trace.distance_m, trace.brake, trace.throttle
    bs, apex = corner.brake_start_m, corner.apex_m
    lo = bs - cfg.BRAKE_SEARCH_M
    if len(d) == 0 or d[-1] < apex:
        return None, None
    idx = np.flatnonzero((d >= lo) & (d <= apex))
    if not np.all(np.isfinite(b[idx])):
        return None, None
    on = b >= cfg.BRAKE_ON
    runs: list[tuple[int, int]] = []  # (first, last) index of each run in W
    for i in idx:
        if on[i]:
            if runs and runs[-1][1] == i - 1:
                runs[-1] = (runs[-1][0], i)
            else:
                runs.append((i, i))
    dropped: list[float] = []
    while len(runs) > 1:
        (s0, e0), (s1, _) = runs[0], runs[1]
        if d[e0] < bs - cfg.BRAKE_SEPARATE_GAP_M and d[s1] <= bs \
                and np.any(th[e0 + 1:s1] >= EXIT_THROTTLE):
            dropped.append(float(d[s0]))
            runs.pop(0)
        else:
            break
    drop = tuple(dropped)
    if len(runs) != 1:
        return None, drop
    s = runs[0][0]
    if s == 0 or on[s - 1] or not np.isfinite(b[s - 1]):
        return None, drop  # already braking when the window opens: no true onset
    onset = float(d[s])
    return (onset if lo <= onset <= bs + cfg.BRAKE_LATE_SEARCH_M else None), drop


def _same_structure(structs: list[tuple[float, ...] | None]) -> bool:
    """True if every lap with a known brake structure dropped the same
    earlier runs (same count, onsets pairwise within BRAKE_STRUCTURE_MATCH_M).
    Unknown structures (None) have no brake point and are skipped here."""
    known = [s for s in structs if s is not None]
    if not known:
        return True
    first = known[0]
    return all(len(s) == len(first) and all(
        abs(a - b) <= cfg.BRAKE_STRUCTURE_MATCH_M for a, b in zip(s, first))
        for s in known[1:])


def _covers(trace: LapTrace, end_m: float) -> bool:
    return len(trace.distance_m) > 0 and trace.distance_m[-1] >= end_m


def _time_ms(trace: LapTrace, start_m: float, end_m: float) -> int | None:
    """Estimated time over [start_m, end_m] (sum of 5 m / v, v floored at
    1 km/h, as corner_metrics). None if not covered or not finite."""
    if not _covers(trace, end_m):
        return None
    d = trace.distance_m
    lo = int(np.searchsorted(d, start_m))
    hi = int(np.searchsorted(d, end_m))
    v = trace.speed_kph[lo:hi + 1]
    if not np.all(np.isfinite(v)):
        return None
    return int(round(float(np.sum(STEP_M / (np.maximum(v, 1.0) / 3.6))) * 1000.0))


def _speed_at(trace: LapTrace, x_m: float) -> float | None:
    if not _covers(trace, x_m):
        return None
    v = float(trace.speed_kph[int(np.searchsorted(trace.distance_m, x_m))])
    return v if math.isfinite(v) else None


def _fmt(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


class RuleEngine:
    def __init__(self, store: ReferenceStore, orders_enabled: bool = True) -> None:
        self._store = store
        # False: never build an order; the corner gets a describe instead.
        self.orders_enabled = orders_enabled
        self._key: tuple | None = None
        self._laps_closed = 0
        self._invalid_run = 0
        self._red_flag = False
        self._lap_dirty = False  # in-progress lap is a pit/out/in-lap or invalid
        self._damage: CarDamage | None = None
        self._armed: dict[tuple, bool] = {}
        self._last_fire: dict[tuple, float] = {}
        self.last_block_reason: str | None = None
        self._reset_history()

    def _reset_history(self) -> None:
        self._traces: list[LapTrace] = []
        self._last_order_lap: dict[int, int] = {}

    # --- inputs --------------------------------------------------------------
    def set_reference_key(self, key: tuple) -> None:
        if key != self._key:
            self._key = key
            self._reset_history()

    def set_lap_state(self, pit_status: int, lap_invalid: int) -> None:
        self._lap_dirty = bool(pit_status != 0 or lap_invalid)

    def on_event(self, code: str) -> None:
        if code == "RDFL":
            self._red_flag = True
        elif code == "SSTA":
            self._red_flag = False

    def on_lap_closed(self, trace: LapTrace, valid: bool) -> None:
        self._laps_closed += 1
        if not valid:
            self._invalid_run += 1
            return
        self._invalid_run = 0
        self._traces.append(trace)
        del self._traces[:-cfg.PROOF_WINDOW_LAPS]

    # --- corner callouts -----------------------------------------------------
    def on_corner_exit(self, corner: Corner, current_lap: LapTrace,
                       now: float) -> Callout | None:
        self.last_block_reason = None
        if self._lap_dirty:
            return None  # pit / out / in-lap or invalid lap: no corner callouts
        if self._key is None or self._store.valid_count(self._key) < cfg.ORDER_MIN_PROOF_LAPS:
            return None  # still learning this track/setup: silent about corners
        best = self._store.best(self._key)
        if best is None or not _covers(current_lap, corner.exit_m) \
                or not _covers(best, corner.exit_m):
            return None
        cur_bp, cur_s = _brake_analysis(current_lap, corner)
        ref_bp, ref_s = _brake_analysis(best, corner)
        hist = [(t, *_brake_analysis(t, corner)) for t in self._traces
                if _covers(t, corner.exit_m)]
        # A lap whose brake runs split differently (e.g. a chicane's first
        # corner dropped as separate in one lap, merged in another) makes
        # brake points incomparable: treat as no brake point at all.
        consistent = _same_structure([cur_s, ref_s] + [s for _, _, s in hist])
        if not consistent:
            cur_bp = ref_bp = None
        if self.orders_enabled:
            req = self._order_request(corner, current_lap, cur_bp, ref_bp,
                                      [(t, bp) for t, bp, _ in hist], consistent)
        else:
            req = None
            self.last_block_reason = "orders disabled"
        if req is not None:
            self._last_order_lap[corner.number] = self._laps_closed
            return Callout("order", f"Melhor: freou aqui, freie {req} m mais tarde.",
                           corner.number, PRIORITY_ORDER, now)
        return self._describe(corner, current_lap, best, cur_bp, ref_bp, now)

    def _describe(self, corner: Corner, cur: LapTrace, ref: LapTrace,
                  cur_bp: float | None, ref_bp: float | None,
                  now: float) -> Callout | None:
        db = cur_bp - ref_bp if cur_bp is not None and ref_bp is not None else 0.0
        ce, re_ = _speed_at(cur, corner.exit_m), _speed_at(ref, corner.exit_m)
        de = ce - re_ if ce is not None and re_ is not None else 0.0
        sb = abs(db) / cfg.MIN_BRAKE_DELTA_M if abs(db) >= cfg.MIN_BRAKE_DELTA_M else 0.0
        se = abs(de) / cfg.MIN_EXIT_DELTA_KPH if abs(de) >= cfg.MIN_EXIT_DELTA_KPH else 0.0
        if sb == 0.0 and se == 0.0:
            return None
        if abs(db) > cfg.MAX_DESCRIBE_BRAKE_DELTA_M:
            return None  # implausible: likely a wrong brake point (window edge)
        if sb >= se:
            word = "tarde" if db > 0 else "cedo"
            text = f"Curva {corner.number}: freou {round(abs(db))} m {word}."
        else:
            word = "acima" if de > 0 else "abaixo"
            text = f"Saída da {corner.number}: {round(abs(de))} km/h {word}."
        return Callout("describe", text, corner.number, PRIORITY_DESCRIBE, now)

    def _order_request(self, corner: Corner, cur: LapTrace, cur_bp: float | None,
                       ref_bp: float | None,
                       hist: list[tuple[LapTrace, float | None]],
                       consistent: bool = True) -> int | None:
        """Meters to ask for ("brake later"), or None if ANY safety rule fails
        (the reason is left in last_block_reason)."""
        reason = self._block_reason()
        if reason is None and not consistent:
            reason = "inconsistent brake structure"
        if reason is None and (cur_bp is None or ref_bp is None):
            reason = "no brake point"
        if reason is None and ref_bp - cur_bp < cfg.MIN_BRAKE_DELTA_M:
            reason = "already at or later than best"
        last = self._last_order_lap.get(corner.number)
        if reason is None and last is not None \
                and self._laps_closed - last < cfg.ORDER_REPEAT_LAPS:
            reason = "repeat window"
        if reason is None and not self._proven(corner, cur, cur_bp, ref_bp, hist):
            reason = "no proof"
        self.last_block_reason = reason
        if reason is not None:
            return None
        gap = ref_bp - cur_bp
        # floor: never ask for more than ORDER_FRACTION of the gap
        return max(1, math.floor(min(cfg.ORDER_FRACTION * gap, cfg.ORDER_MAX_M)))

    def _proven(self, corner: Corner, cur: LapTrace, cur_bp: float,
                ref_bp: float, hist: list[tuple[LapTrace, float | None]]) -> bool:
        """Proof in the driver's own valid laps that braking later here is faster.
        Every lap is timed over the SAME stretch: earliest brake onset among
        current, reference and history laps -> corner.exit_m. Needs
        >= ORDER_MIN_PROOF_LAPS laps that braked later than now (by at least
        MIN_BRAKE_DELTA_M) each faster than EVERY other lap (earlier-braking
        laps, laps without a clear onset, and the current lap), and the
        fastest of all those laps must be a later-braking one."""
        start = min([cur_bp, ref_bp] + [bp for _, bp in hist if bp is not None])
        end = corner.exit_m
        cur_t = _time_ms(cur, start, end)
        if cur_t is None:
            return False
        cut = cur_bp + cfg.MIN_BRAKE_DELTA_M
        later, others = [], [cur_t]
        for t, bp in hist:
            tm = _time_ms(t, start, end)
            if tm is None:
                continue
            (later if bp is not None and bp >= cut else others).append(tm)
        others_best = min(others)
        proof = [tm for tm in later if tm < others_best]
        return len(proof) >= cfg.ORDER_MIN_PROOF_LAPS and min(later) < others_best

    def _block_reason(self) -> str | None:
        if self._lap_dirty:
            return "lap in progress not clean"
        if self._red_flag:
            return "red flag"
        if self._invalid_run >= 2:
            return "two invalid laps"
        dmg = self._damage
        if dmg is None:
            return "damage unknown"  # never order blind
        for i, name in DAMAGE_COMPONENTS.items():
            if i < len(dmg.components) and dmg.components[i] > 0:
                return f"damage: {name}"
        for i, w in enumerate(WHEELS):
            if dmg.tyre_damage[i] > 0:
                return f"damage: tyre {w}"
            if dmg.brake_damage[i] > 0:
                return f"damage: brake {w}"
        return None

    # --- state callouts ------------------------------------------------------
    def on_state(self, telemetry: CarTelemetry | None, status: CarStatus | None,
                 damage: CarDamage | None, now: float) -> list[Callout]:
        if damage is not None:
            self._damage = damage
        out: list[Callout] = []
        if telemetry is not None:
            for i, w in enumerate(WHEELS):
                t = telemetry.tyre_surface[i]
                self._check(out, ("tyre", i), t > cfg.TYRE_SURFACE_MAX_C,
                            f"Pneu {w} quente: {t} graus.", now)
            for i, w in enumerate(WHEELS):
                t = telemetry.brake_temps[i]
                self._check(out, ("brake", i), t > cfg.BRAKE_TEMP_MAX_C,
                            f"Freio {w} quente: {t} graus.", now)
        if status is not None:
            f = status.fuel_remaining_laps
            if f >= 0:  # negative = unknown/meaningless MFD value: no warning
                self._check(out, ("fuel",), f < cfg.FUEL_LAPS_WARN,
                            f"Combustível baixo: {_fmt(f)} voltas.", now)
        return out

    def _check(self, out: list[Callout], key: tuple, over: bool, text: str,
               now: float) -> None:
        """Once per episode (re-armed when back under the limit), and never
        twice for the same key within STATE_COOLDOWN_S."""
        if not over:
            self._armed[key] = True
            return
        if not self._armed.get(key, True):
            return
        if now - self._last_fire.get(key, -math.inf) < cfg.STATE_COOLDOWN_S:
            return  # stays armed: fires after the cool-down if still over
        self._armed[key] = False
        self._last_fire[key] = now
        out.append(Callout("state", text, None, PRIORITY_STATE, now, key=key))

    def rearm(self, key: tuple) -> None:
        """A state warning was discarded unspoken: let it fire again (after
        STATE_COOLDOWN_S from its last firing) while still over the limit."""
        self._armed[key] = True
