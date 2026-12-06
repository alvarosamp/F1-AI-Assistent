"""Rule engine: describe / order / state callouts (pt-BR, no LLM).

Wiring expected from the caller:
- set_reference_key(key) whenever reference_key(session, setup) is known or
  changes; a new key resets the per-corner history and order state, and the
  engine is silent about corners until the store has ORDER_MIN_PROOF_LAPS
  valid laps for that key.
- set_corners(corner_map.corners()) after each CornerMap update; these are
  the corners recorded by on_lap_closed.
- on_lap_closed(trace, valid) for every closed lap (after store.add).
- on_corner_exit(corner, partial_lap, now) when the car passes corner.exit_m.
- on_state(telemetry, status, damage, now) on each state tick (any arg may be
  None if that packet has not arrived yet).
- on_event(code) for event packets ("RDFL" blocks orders, "SSTA" clears it).

Orders are only "brake later" and only under all safety rules (see
_order_request). Unknown damage state (no CarDamage seen yet) blocks orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from . import config as cfg
from .corners import Corner, corner_metrics
from .laps import LapTrace, ReferenceStore
from .packets import CarDamage, CarStatus, CarTelemetry

WHEELS = ("RL", "RR", "FL", "FR")  # order of the 4-wheel arrays in the packets
# CarDamage.components indices that are real damage/faults: wings (0-2), floor,
# diffuser, sidepod, DRS fault, ERS fault, gearbox, engine, blown, seized.
# 10-15 are power-unit WEAR, which grows in normal use and is not damage.
DAMAGE_COMPONENTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17)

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


@dataclass
class _Sample:
    brake_m: float | None  # where this lap actually started braking
    exit_kph: float
    time_ms: int


def _brake_point(trace: LapTrace, corner: Corner) -> float | None:
    d = trace.distance_m
    m = ((d >= corner.brake_start_m - cfg.BRAKE_SEARCH_M) & (d <= corner.apex_m)
         & (trace.brake >= cfg.BRAKE_ON))
    idx = np.flatnonzero(m)
    return float(d[idx[0]]) if len(idx) else None


def _sample(trace: LapTrace, corner: Corner) -> _Sample | None:
    d = trace.distance_m
    if len(d) == 0 or d[-1] < corner.exit_m:
        return None  # lap does not cover this corner (yet)
    lo = int(np.searchsorted(d, corner.brake_start_m))
    hi = int(np.searchsorted(d, corner.exit_m))
    if not np.all(np.isfinite(trace.speed_kph[lo:hi + 1])):
        return None
    m = corner_metrics(trace, [corner])[corner.number]
    return _Sample(_brake_point(trace, corner), m.exit_speed_kph, m.corner_time_ms)


def _fmt(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


class RuleEngine:
    def __init__(self, store: ReferenceStore) -> None:
        self._store = store
        self._key: tuple | None = None
        self._corners: list[Corner] = []
        self._laps_closed = 0
        self._invalid_run = 0
        self._red_flag = False
        self._damage: CarDamage | None = None
        self._armed: dict[tuple, bool] = {}
        self._last_fire: dict[tuple, float] = {}
        self._reset_history()

    def _reset_history(self) -> None:
        self._history: dict[int, list[_Sample]] = {}
        self._last_order_lap: dict[int, int] = {}

    # --- inputs --------------------------------------------------------------
    def set_reference_key(self, key: tuple) -> None:
        if key != self._key:
            self._key = key
            self._reset_history()

    def set_corners(self, corners: list[Corner]) -> None:
        self._corners = list(corners)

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
        for c in self._corners:
            s = _sample(trace, c)
            if s is not None and s.brake_m is not None:
                h = self._history.setdefault(c.number, [])
                h.append(s)
                del h[:-cfg.PROOF_WINDOW_LAPS]

    # --- corner callouts -----------------------------------------------------
    def on_corner_exit(self, corner: Corner, current_lap: LapTrace,
                       now: float) -> Callout | None:
        if self._key is None or self._store.valid_count(self._key) < cfg.ORDER_MIN_PROOF_LAPS:
            return None  # still learning this track/setup: silent about corners
        best = self._store.best(self._key)
        if best is None:
            return None
        cur = _sample(current_lap, corner)
        ref = _sample(best, corner)
        if cur is None or ref is None:
            return None
        req = self._order_request(corner, cur, ref)
        if req is not None:
            self._last_order_lap[corner.number] = self._laps_closed
            return Callout("order", f"Na sua melhor, você freou aqui. Freie {req} m mais tarde.",
                           corner.number, PRIORITY_ORDER, now)
        return self._describe(corner, cur, ref, now)

    def _describe(self, corner: Corner, cur: _Sample, ref: _Sample,
                  now: float) -> Callout | None:
        db = (cur.brake_m - ref.brake_m
              if cur.brake_m is not None and ref.brake_m is not None else 0.0)
        de = cur.exit_kph - ref.exit_kph
        sb = abs(db) / cfg.MIN_BRAKE_DELTA_M if abs(db) >= cfg.MIN_BRAKE_DELTA_M else 0.0
        se = abs(de) / cfg.MIN_EXIT_DELTA_KPH if abs(de) >= cfg.MIN_EXIT_DELTA_KPH else 0.0
        if sb == 0.0 and se == 0.0:
            return None
        if sb >= se:
            word = "mais tarde" if db > 0 else "mais cedo"
            text = f"Curva {corner.number}: freou {round(abs(db))} m {word} que seu melhor."
        else:
            word = "acima" if de > 0 else "abaixo"
            text = f"Saída da {corner.number}: {round(abs(de))} km/h {word}."
        return Callout("describe", text, corner.number, PRIORITY_DESCRIBE, now)

    def _order_request(self, corner: Corner, cur: _Sample, ref: _Sample) -> int | None:
        """Meters to ask for ("brake later"), or None if ANY safety rule fails."""
        if self._blocked() or cur.brake_m is None or ref.brake_m is None:
            return None
        gap = ref.brake_m - cur.brake_m
        if gap < cfg.MIN_BRAKE_DELTA_M:
            return None  # already equal to (or later than) the best lap
        last = self._last_order_lap.get(corner.number)
        if last is not None and self._laps_closed - last < cfg.ORDER_REPEAT_LAPS:
            return None
        if not self._proven(corner.number, cur):
            return None
        # round half up (Python's round() is banker's: 4.5 -> 4, 1.5 -> 2)
        return max(1, math.floor(min(cfg.ORDER_FRACTION * gap, cfg.ORDER_MAX_M) + 0.5))

    def _proven(self, number: int, cur: _Sample) -> bool:
        """Proof in the driver's own valid laps that braking later here is faster:
        >= ORDER_MIN_PROOF_LAPS laps that braked later than now (by at least
        MIN_BRAKE_DELTA_M) each beat the corner time of EVERY earlier-braking
        lap (current lap included), and the best corner time of all recorded
        laps came from a later-braking lap."""
        hist = self._history.get(number, [])
        cut = cur.brake_m + cfg.MIN_BRAKE_DELTA_M
        later = [h for h in hist if h.brake_m >= cut]
        earlier_best = min([h.time_ms for h in hist if h.brake_m < cut] + [cur.time_ms])
        proof = [h for h in later if h.time_ms < earlier_best]
        if len(proof) < cfg.ORDER_MIN_PROOF_LAPS:
            return False
        fastest = min(hist, key=lambda h: h.time_ms)
        return fastest.brake_m >= cut

    def _blocked(self) -> bool:
        if self._red_flag or self._invalid_run >= 2:
            return True
        dmg = self._damage
        if dmg is None:
            return True  # damage state unknown: never order blind
        return (any(dmg.components[i] > 0 for i in DAMAGE_COMPONENTS
                    if i < len(dmg.components))
                or any(x > 0 for x in dmg.tyre_damage)
                or any(x > 0 for x in dmg.brake_damage))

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
        out.append(Callout("state", text, None, PRIORITY_STATE, now))
