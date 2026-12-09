from dataclasses import fields

import numpy as np

from engenheiro.corners import Corner, CornerMap, detect_corners
from engenheiro.laps import STEP_M, LapTrace, ReferenceStore
from engenheiro.packets import CarDamage, CarStatus, CarTelemetry
from engenheiro.rules import Callout, RuleEngine, _brake_point

N = 200  # 1000 m
KEY = ("track", "setup", "dry")
C1 = Corner(1, brake_start_m=300.0, apex_m=380.0, exit_m=480.0, min_speed_kph=80.0)


# NOTE: traces are on the 5 m grid, so brake points are multiples of 5 m.
def lap(bp=300.0, vmin=80.0, exit_v=200.0, time_ms=90000, valid=True, upto=None):
    """Synthetic lap with one corner: full speed until brake point `bp`,
    linear drop to `vmin` at 380 m, linear rise to `exit_v` at 480 m, then
    back to top by 580 m. Braking later -> less time in the corner window."""
    d = np.arange(N) * float(STEP_M)
    top = 300.0
    v = np.full(N, top)
    br = np.zeros(N)
    th = np.ones(N)
    for i, x in enumerate(d):
        if bp <= x <= 380:
            v[i] = top + (vmin - top) * (x - bp) / (380 - bp)
            br[i] = 1.0
            th[i] = 0.0
        elif 380 < x <= 480:
            v[i] = vmin + (exit_v - vmin) * (x - 380) / 100
            th[i] = 0.5
        elif 480 < x <= 580:
            v[i] = exit_v + (top - exit_v) * (x - 480) / 100
    if upto is not None:  # partial lap in progress
        k = int(upto // STEP_M) + 1
        d, v, br, th = d[:k], v[:k], br[:k], th[:k]
    return LapTrace(d, v, br, th, time_ms, valid)


def make(cls, **kw):
    vals = {f.name: 0 for f in fields(cls)}
    vals.update(kw)
    return cls(**vals)


def tele(surface=(90, 90, 90, 90), brakes=(500, 500, 500, 500)):
    return make(CarTelemetry, tyre_surface=surface, brake_temps=brakes,
                tyre_inner=(200, 200, 200, 200), tyre_pressure=(30.0,) * 4,
                surface_type=(0,) * 4)


def status(fuel_laps=10.0):
    return make(CarStatus, fuel_remaining_laps=fuel_laps)


def damage(components=(0,) * 18, tyre=(0,) * 4, brake=(0,) * 4):
    return CarDamage((5.0,) * 4, tyre, brake, (0,) * 4, components)


def engine_with(laps, key=KEY, healthy=True):
    """Store + engine fed with the given valid laps (closed in order)."""
    store = ReferenceStore()
    eng = RuleEngine(store)
    eng.set_reference_key(key)
    if healthy:
        eng.on_state(tele(), status(), damage(), now=0.0)
    for t in laps:
        store.add(key, t)
        eng.on_lap_closed(t, t.valid)
    return store, eng


# Three proof laps: all brake at 300 m and are faster in the corner than a
# lap braking earlier. Best lap (lowest time_ms) brakes at 300 m.
PROOF = [lap(300, time_ms=90000), lap(300, time_ms=90100), lap(300, time_ms=90200)]


def exit_now(eng, bp=300.0, vmin=80.0, exit_v=200.0, now=10.0):
    return eng.on_corner_exit(C1, lap(bp, vmin, exit_v, upto=490), now)


def test_silent_until_three_valid_laps():
    store, eng = engine_with(PROOF[:2])
    assert exit_now(eng, bp=308) is None
    store.add(KEY, PROOF[2])
    eng.on_lap_closed(PROOF[2], True)
    c = exit_now(eng, bp=308)
    assert c is not None and c.kind == "describe"


def test_describe_text_with_delta():
    _, eng = engine_with(PROOF)
    c = exit_now(eng, bp=310, now=12.5)
    assert c == Callout("describe", "Curva 1: freou 10 m tarde.",
                        1, 3, 12.5)
    assert exit_now(eng, exit_v=195).text == "Saída da 1: 5 km/h abaixo."
    assert exit_now(eng, exit_v=207).text == "Saída da 1: 7 km/h acima."
    # Larger meaningful delta wins: 5 m later vs 10 km/h slower exit.
    assert exit_now(eng, bp=305, exit_v=190).text == "Saída da 1: 10 km/h abaixo."
    # Noise only (0 m, 2 km/h) -> nothing.
    assert exit_now(eng, bp=300, exit_v=198) is None
    # Earlier braking described when orders are blocked (red flag).
    eng.on_event("RDFL")
    c = exit_now(eng, bp=285)
    assert c.kind == "describe"
    assert c.text == "Curva 1: freou 15 m cedo."


def test_order_requires_proof_and_is_capped_at_5m():
    _, eng = engine_with(PROOF)
    c = exit_now(eng, bp=280)  # 20 m early -> 30% = 6 m -> capped at 5 m
    assert c.kind == "order"
    assert c.text == "Melhor: freou aqui, freie 5 m mais tarde."
    # Later braking that was SLOWER (deeper minimum) is no proof.
    slow = [lap(300, vmin=40, time_ms=90000), lap(300, vmin=40, time_ms=90100),
            lap(300, vmin=40, time_ms=90200)]
    _, eng2 = engine_with(slow)
    c2 = exit_now(eng2, bp=280)
    assert c2 is None or c2.kind == "describe"


def test_no_order_when_fewer_than_three_proof_laps():
    laps = [lap(300, time_ms=90000), lap(300, time_ms=90100), lap(280, time_ms=90200)]
    _, eng = engine_with(laps)
    c = exit_now(eng, bp=280)
    assert c.kind == "describe"
    assert c.text == "Curva 1: freou 20 m cedo."


def test_order_text_cites_best_lap():
    _, eng = engine_with(PROOF)
    c = exit_now(eng, bp=290, now=33.0)  # 10 m early -> 3 m
    assert c == Callout("order", "Melhor: freou aqui, freie 3 m mais tarde.",
                        1, 2, 33.0)


def test_no_order_after_damage_or_red_flag():
    _, eng = engine_with(PROOF)
    wing = (10,) + (0,) * 17
    eng.on_state(tele(), status(), damage(components=wing), now=1.0)
    assert exit_now(eng, bp=280).kind == "describe"
    eng.on_state(tele(), status(), damage(brake=(0, 0, 20, 0)), now=2.0)
    assert exit_now(eng, bp=280).kind == "describe"
    eng.on_state(tele(), status(), damage(), now=3.0)
    eng.on_event("RDFL")
    assert exit_now(eng, bp=280).kind == "describe"
    eng.on_event("SSTA")
    assert exit_now(eng, bp=280).kind == "order"


def test_no_order_without_known_damage_state():
    _, eng = engine_with(PROOF, healthy=False)
    assert exit_now(eng, bp=280).kind == "describe"


def test_engine_wear_is_not_damage():
    _, eng = engine_with(PROOF)
    wear = (0,) * 10 + (15,) * 6 + (0, 0)  # MGU-H/ES/CE/ICE/MGU-K/TC wear
    eng.on_state(tele(), status(), damage(components=wear), now=1.0)
    assert exit_now(eng, bp=280).kind == "order"


def test_order_not_repeated_for_two_laps():
    store, eng = engine_with(PROOF)
    assert exit_now(eng, bp=280).kind == "order"
    assert exit_now(eng, bp=280).kind == "describe"  # same lap
    t = lap(300, time_ms=90300)
    store.add(KEY, t)
    eng.on_lap_closed(t, True)
    assert exit_now(eng, bp=280).kind == "describe"  # 1 lap later
    store.add(KEY, t)
    eng.on_lap_closed(t, True)
    assert exit_now(eng, bp=280).kind == "order"     # 2 laps later
    # Driver now matches the reference (within 3 m): no order.
    store.add(KEY, t)
    eng.on_lap_closed(t, True)
    store.add(KEY, t)
    eng.on_lap_closed(t, True)
    c = exit_now(eng, bp=298)
    assert c is None or c.kind != "order"


def test_no_order_when_already_later_than_best():
    _, eng = engine_with(PROOF)
    c = exit_now(eng, bp=310)
    assert c.kind == "describe"
    assert c.text == "Curva 1: freou 10 m tarde."


def test_no_order_after_two_consecutive_invalid_laps():
    _, eng = engine_with(PROOF)
    bad = lap(300, valid=False)
    eng.on_lap_closed(bad, False)
    assert exit_now(eng, bp=280).kind == "order"  # one invalid lap is fine
    eng.on_lap_closed(bad, False)
    eng.on_lap_closed(bad, False)
    assert exit_now(eng, bp=280).kind == "describe"
    eng.on_lap_closed(PROOF[0], True)
    assert exit_now(eng, bp=280).kind == "order"


def test_state_tyre_hot_and_fuel_low():
    eng = RuleEngine(ReferenceStore())  # no lap history needed
    out = eng.on_state(tele(surface=(90, 90, 110, 90)), status(), damage(), now=0.0)
    assert len(out) == 1
    assert out[0].kind == "state" and "FL" in out[0].text and out[0].priority == 1
    assert out[0].corner is None and out[0].created_at == 0.0
    # Same episode -> silent.
    assert eng.on_state(tele(surface=(90, 90, 112, 90)), status(), damage(), 5.0) == []
    # Cools down, heats again within 20 s of the last warning -> silent.
    eng.on_state(tele(), status(), damage(), now=6.0)
    assert eng.on_state(tele(surface=(90, 90, 110, 90)), status(), damage(), 10.0) == []
    # Cools, heats again after the cool-down -> fires (new episode).
    eng.on_state(tele(), status(), damage(), now=11.0)
    again = eng.on_state(tele(surface=(90, 90, 110, 90)), status(), damage(), 25.0)
    assert len(again) == 1 and "FL" in again[0].text
    # Inner temperature and pressure are ignored.
    hot_inner = make(CarTelemetry, tyre_surface=(90,) * 4, brake_temps=(500,) * 4,
                     tyre_inner=(130,) * 4, tyre_pressure=(40.0,) * 4,
                     surface_type=(0,) * 4)
    assert eng.on_state(hot_inner, status(), damage(), 100.0) == []
    # Rear-right wheel (index 1) is named RR.
    rr = eng.on_state(tele(surface=(90, 120, 90, 90)), status(), damage(), 101.0)
    assert len(rr) == 1 and "RR" in rr[0].text
    # Fuel low and brake hot.
    fuel = eng.on_state(tele(), status(fuel_laps=2.5), damage(), 200.0)
    assert len(fuel) == 1 and fuel[0].kind == "state"
    assert "2,5" in fuel[0].text
    brake = eng.on_state(tele(brakes=(500, 500, 1100, 500)), status(fuel_laps=2.5),
                         damage(), 201.0)
    assert len(brake) == 1 and "FL" in brake[0].text and "Freio" in brake[0].text


def test_new_setup_means_silent_again():
    store, eng = engine_with(PROOF)
    assert exit_now(eng, bp=280).kind == "order"
    other = ("track", "other-setup", "dry")
    eng.set_reference_key(other)
    assert exit_now(eng, bp=280) is None
    assert exit_now(eng, bp=308) is None
    # Two laps on the new key: still silent; history did not carry over.
    for t in PROOF[:2]:
        store.add(other, t)
        eng.on_lap_closed(t, True)
    assert exit_now(eng, bp=280) is None
    store.add(other, PROOF[2])
    eng.on_lap_closed(PROOF[2], True)
    assert exit_now(eng, bp=280).kind == "order"
    # Setting the same key again does not reset.
    eng.set_reference_key(other)
    assert exit_now(eng, bp=308).kind == "describe"


def real_map_engine(late_vmin, early_bp=290):
    """Wire the REAL CornerMap: 3 laps braking at 300 m, then one braking at
    `early_bp` (80 km/h minimum) closed last, so the map's corner starts
    there. The current lap brakes at 280 m."""
    late = [lap(300, vmin=late_vmin, time_ms=90000 + i) for i in range(3)]
    early = lap(early_bp, vmin=80, time_ms=91000)
    store, cm = ReferenceStore(), CornerMap()
    eng = RuleEngine(store)
    eng.set_reference_key(KEY)
    eng.on_state(tele(), status(), damage(), 0.0)
    for t in late + [early]:
        store.add(KEY, t)
        cm.update(t)
        eng.on_lap_closed(t, True)
    corner = cm.corners()[0]
    return eng.on_corner_exit(corner, lap(280, vmin=80, upto=500), 10.0)


def test_late_braking_but_slower_gives_no_order_with_real_corner_map():
    for vmin in (65, 70):  # later braking overshoots: slower over the same stretch
        c = real_map_engine(vmin)
        assert c is not None and c.kind == "describe"
        assert c.text == "Curva 1: freou 20 m cedo."
        # Map corner from a 280 m lap: the 300 m laps brake > 15 m after the
        # map's brake_start, so their brake point is unknown -> still no order.
        c = real_map_engine(vmin, early_bp=280)
        assert c is None or c.kind != "order"


def test_late_braking_and_faster_gives_order_with_real_corner_map():
    c = real_map_engine(80)
    assert c.kind == "order"
    assert c.text == "Melhor: freou aqui, freie 5 m mais tarde."


def test_order_request_rounds_down():
    _, eng = engine_with(PROOF)
    c = exit_now(eng, bp=295)  # 5 m gap -> 1.5 -> 1 m (never above 30%)
    assert c.text == "Melhor: freou aqui, freie 1 m mais tarde."


def test_no_brake_onset_when_already_braking_at_window_start():
    _, eng = engine_with(PROOF)
    # Brakes from 200 m: brake already on when the 60 m search window opens
    # (240 m), so there is no true onset in the window -> no brake point.
    c = exit_now(eng, bp=200)
    assert c is None or c.kind != "order"
    assert eng.last_block_reason == "no brake point"


def test_block_reason_is_recorded():
    _, eng = engine_with(PROOF)
    eng.on_state(tele(), status(), damage(components=(10,) + (0,) * 17), now=1.0)
    exit_now(eng, bp=280)
    assert eng.last_block_reason == "damage: front_left_wing"
    eng.on_state(tele(), status(), damage(brake=(0, 0, 20, 0)), now=2.0)
    exit_now(eng, bp=280)
    assert eng.last_block_reason == "damage: brake FL"
    eng.on_state(tele(), status(), damage(), now=3.0)
    assert exit_now(eng, bp=280).kind == "order"
    assert eng.last_block_reason is None


def test_negative_fuel_laps_is_unknown():
    eng = RuleEngine(ReferenceStore())
    assert eng.on_state(tele(), status(fuel_laps=-1.2), damage(), 0.0) == []


def chicane(bp1, time_ms=90000, upto=None):
    """Two close corners: C1 braked from bp1 for 15 m (300 -> 200 km/h),
    partial recovery, then C2 braked from 300 m to 380 m (80 km/h)."""
    d = np.arange(N) * float(STEP_M)
    v, br, th = np.full(N, 300.0), np.zeros(N), np.ones(N)
    for i, x in enumerate(d):
        if bp1 <= x <= bp1 + 15:
            v[i], br[i], th[i] = 300 - 100 * (x - bp1) / 15, 1.0, 0.0
        elif bp1 + 15 < x < 300:
            v[i] = 200 + 40 * (x - bp1 - 15) / (300 - bp1 - 15)
        elif 300 <= x <= 380:
            v[i], br[i], th[i] = 240 + (80 - 240) * (x - 300) / 80, 1.0, 0.0
        elif 380 < x <= 480:
            v[i], th[i] = 80 + 120 * (x - 380) / 100, 0.5
        elif 480 < x <= 580:
            v[i] = 200 + (x - 480)
    if upto is not None:
        k = int(upto // STEP_M) + 1
        d, v, br, th = d[:k], v[:k], br[:k], th[:k]
    return LapTrace(d, v, br, th, time_ms, True)


def test_chicane_previous_corner_braking_is_not_this_corners_brake_point():
    corners = detect_corners(chicane(250))
    assert len(corners) == 2
    c2 = corners[-1]
    assert c2.brake_start_m == 300.0
    assert _brake_point(chicane(250), c2) == 300.0
    assert _brake_point(chicane(245), c2) == 300.0
    store = ReferenceStore()
    eng = RuleEngine(store)
    eng.set_reference_key(KEY)
    eng.on_state(tele(), status(), damage(), 0.0)
    for i in range(3):
        t = chicane(255, time_ms=90000 + i)
        store.add(KEY, t)
        eng.on_lap_closed(t, True)
    c = eng.on_corner_exit(c2, chicane(245, upto=490), 10.0)
    assert c is None or c.kind != "order"


def test_brake_point_single_corner_onset():
    assert _brake_point(lap(285), C1) == 285.0   # earlier than the map's 300 m
    assert _brake_point(lap(300), C1) == 300.0
    assert _brake_point(lap(310), C1) == 310.0   # later than the map's 300 m
    assert _brake_point(lap(250), C1) == 250.0   # 50 m early: still in window


def test_brake_point_none_when_trail_braking_into_corner():
    # Brake already on since 200 m (before the 60 m window) through 300 m.
    assert _brake_point(lap(200), C1) is None


def runs_lap(runs, time_ms=90000, throttle_between=1.0):
    """Lap with brake applied on the given (start, end) runs; speed drops
    8 km/h per bin while braking (min 80) and rises 2 km/h per bin otherwise.
    Throttle is 0 while braking, `throttle_between` elsewhere."""
    d = np.arange(N) * float(STEP_M)
    br = np.zeros(N)
    for a, b in runs:
        br[(d >= a) & (d <= b)] = 1.0
    v = np.full(N, 300.0)
    for i in range(1, N):
        v[i] = max(80.0, v[i - 1] - 8) if br[i] else min(300.0, v[i - 1] + 2)
    th = np.where(br > 0, 0.0, throttle_between)
    return LapTrace(d, v, br, th, time_ms, True)


def test_dab_before_corner_then_late_rebrake_is_ambiguous():
    assert _brake_point(runs_lap([(285, 290), (310, 380)]), C1) is None
    assert _brake_point(runs_lap([(280, 290), (305, 380)]), C1) is None
    store = ReferenceStore()
    eng = RuleEngine(store)
    eng.set_reference_key(KEY)
    eng.on_state(tele(), status(), damage(), 0.0)
    for i in range(4):
        t = runs_lap([(285, 290), (310, 380)], time_ms=89000 + i)
        store.add(KEY, t)
        eng.on_lap_closed(t, True)
    c = eng.on_corner_exit(C1, runs_lap([(300, 380)], time_ms=91000), 10.0)
    assert c is None or c.kind != "order"


def test_late_onset_only_within_15m_of_brake_start():
    assert _brake_point(runs_lap([(305, 380)]), C1) == 305.0
    assert _brake_point(runs_lap([(315, 380)]), C1) == 315.0
    assert _brake_point(runs_lap([(320, 380)]), C1) is None
    assert _brake_point(runs_lap([(370, 380)]), C1) is None


def test_earlier_run_without_throttle_recovery_is_ambiguous():
    # Brake on at 300 (run from 295) but a dab at 280-285 with no throttle
    # pick-up between them: cannot tell where this corner's braking began.
    lap_ = runs_lap([(280, 285), (295, 380)], throttle_between=0.2)
    assert _brake_point(lap_, C1) is None
    # Same, but throttle back to full between the runs: separate corner.
    assert _brake_point(runs_lap([(280, 285), (295, 380)]), C1) == 295.0


def _engine_with_history(history):
    store = ReferenceStore()
    eng = RuleEngine(store)
    eng.set_reference_key(KEY)
    eng.on_state(tele(), status(), damage(), 0.0)
    for t in history:
        store.add(KEY, t)
        eng.on_lap_closed(t, True)
    return eng


def test_brake_on_at_bs_released_then_rebraked_is_ambiguous():
    # Brake on at bs (295-300), released, braked again from 310: the main
    # braking is at 310, so 295 is not this corner's brake point.
    cur = runs_lap([(295, 300), (310, 380)], time_ms=91000)
    assert _brake_point(cur, C1) is None
    assert _brake_point(runs_lap([(300, 300), (310, 380)]), C1) is None
    eng = _engine_with_history(
        [runs_lap([(305, 380)], time_ms=89000 + i) for i in range(4)])
    c = eng.on_corner_exit(C1, cur, 10.0)
    assert c is None or c.kind != "order"
    assert eng.last_block_reason == "no brake point"


def test_braking_after_the_apex_is_outside_the_window():
    # A second run that starts after the apex (380 m) is not this corner's.
    assert _brake_point(runs_lap([(295, 320), (385, 450)]), C1) == 295.0
    # ...but a second run starting at the apex is inside the window: None.
    assert _brake_point(runs_lap([(290, 320), (380, 400)]), C1) is None


def test_lift_inside_one_braking_zone_is_ambiguous():
    # Brake dips below BRAKE_ON for one 5 m bin, no throttle: two runs.
    assert _brake_point(runs_lap([(290, 325), (335, 380)], throttle_between=0.0), C1) is None
    assert _brake_point(runs_lap([(285, 290), (300, 380)], throttle_between=0.0), C1) is None
    assert _brake_point(runs_lap([(305, 340), (350, 380)], throttle_between=0.0), C1) is None


def test_brake_point_window_edges():
    # Onset exactly at bs - 60 (off before it) is found; one bin earlier the
    # run is already on when the window opens: no true onset -> None.
    assert _brake_point(runs_lap([(240, 380)]), C1) == 240.0
    assert _brake_point(runs_lap([(235, 380)]), C1) is None
    # Onset at bs + 15 is found, bs + 20 is not.
    assert _brake_point(runs_lap([(315, 380)]), C1) == 315.0
    assert _brake_point(runs_lap([(320, 380)]), C1) is None
    # Dab exactly at bs - 60 then onset after bs: two runs -> None. A dab just
    # outside the window is ignored.
    assert _brake_point(runs_lap([(240, 240), (305, 380)]), C1) is None
    assert _brake_point(runs_lap([(235, 235), (305, 380)]), C1) == 305.0
    # Trace that stops before the apex: cannot rule out a re-brake -> None.
    t = runs_lap([(300, 380)])
    k = int(370 // STEP_M) + 1
    short = LapTrace(t.distance_m[:k], t.speed_kph[:k], t.brake[:k],
                     t.throttle[:k], t.time_ms, True)
    assert _brake_point(short, C1) is None


def test_chicane_merged_in_current_lap_is_inconsistent():
    # Best/history laps brake for the first corner at 255-265, full throttle,
    # then brake from 300 (first run dropped as another corner -> bp 300).
    # The current lap holds the brake from 255 (or 265) through the corner:
    # one run, bp 255. Comparing them would order "brake later" into the
    # first corner -> no order.
    for cur_runs in ([(255, 380)], [(265, 380)]):
        eng = _engine_with_history(
            [runs_lap([(255, 265), (300, 380)], time_ms=89000 + i) for i in range(4)])
        c = eng.on_corner_exit(C1, runs_lap(cur_runs, time_ms=91000), 10.0)
        assert c is None or c.kind != "order"
        assert eng.last_block_reason == "inconsistent brake structure"


def test_symmetric_chicane_still_orders_with_proof():
    # Every lap has the separate first-corner run (onsets within 10 m).
    assert _brake_point(runs_lap([(255, 265), (300, 380)]), C1) == 300.0
    eng = _engine_with_history(
        [runs_lap([(255, 265), (300, 380)], time_ms=89000 + i) for i in range(4)])
    c = eng.on_corner_exit(C1, runs_lap([(250, 260), (290, 380)], time_ms=91000), 10.0)
    assert c is not None and c.kind == "order"
    assert c.text == "Melhor: freou aqui, freie 3 m mais tarde."


def test_nan_brake_inside_window_is_unknown():
    t = runs_lap([(300, 380)])
    t.brake[int(340 // STEP_M)] = np.nan
    assert _brake_point(t, C1) is None
    t = runs_lap([(300, 380)])
    t.brake[int(250 // STEP_M)] = np.nan
    assert _brake_point(t, C1) is None
    # NaN just before the window opens: cannot tell 240 is a true onset.
    t = runs_lap([(200, 380)])
    t.brake[int(235 // STEP_M)] = np.nan
    assert _brake_point(t, C1) is None


# --- Task 9 fix round 1: speakable texts, orders-off describe, state rearm ----
def test_every_template_is_spoken_in_full():
    import re
    from engenheiro.speech import FakeSpeaker, SpeechQueue
    _, eng = engine_with(PROOF)
    _, off = engine_with(PROOF)
    off.orders_enabled = False
    texts = {
        "brake late": exit_now(eng, bp=310).text,
        "brake early": exit_now(off, bp=280).text,
        "exit below": exit_now(eng, exit_v=195).text,
        "exit above": exit_now(eng, exit_v=207).text,
        "order": exit_now(eng, bp=280).text,
    }
    hot = RuleEngine(ReferenceStore()).on_state(
        tele(surface=(90, 90, 110, 90), brakes=(500, 500, 1100, 500)),
        status(fuel_laps=2.5), None, now=1.0)
    for c in hot:
        texts[c.text.split()[0]] = c.text
    assert texts["brake late"] == "Curva 1: freou 10 m tarde."
    assert texts["brake early"] == "Curva 1: freou 20 m cedo."
    assert texts["order"] == "Melhor: freou aqui, freie 5 m mais tarde."
    assert {"Pneu", "Freio", "Combustível"} <= set(texts)
    for name, text in texts.items():
        sp = FakeSpeaker()
        q = SpeechQueue(sp)
        q.push(Callout("describe", text, None, 3, 0.0), 0.0)
        q.tick(0.1)
        assert sp.spoken == [text], name
        assert re.search(r"\d", sp.spoken[0]), name
    assert "melhor" in texts["order"].lower()


def test_orders_disabled_engine_describes_instead():
    _, eng = engine_with(PROOF)
    eng.orders_enabled = False
    c = exit_now(eng, bp=280)
    assert c.kind == "describe" and c.text == "Curva 1: freou 20 m cedo."
    assert eng.last_block_reason == "orders disabled"
    assert eng._last_order_lap == {}
    eng.orders_enabled = True
    assert exit_now(eng, bp=280).kind == "order"
    assert RuleEngine(ReferenceStore()).orders_enabled is True


def test_state_rearm_fires_again_after_cooldown():
    eng = RuleEngine(ReferenceStore())
    hot = tele(surface=(90, 90, 110, 90))
    [c] = eng.on_state(hot, None, None, now=0.0)
    assert c.key == ("tyre", 2) and c.kind == "state"
    assert eng.on_state(hot, None, None, now=1.0) == []      # same episode
    eng.rearm(c.key)
    assert eng.on_state(hot, None, None, now=5.0) == []      # cool-down
    [c2] = eng.on_state(hot, None, None, now=20.5)
    assert c2.text == c.text
    assert eng.on_state(hot, None, None, now=50.0) == []     # disarmed again


def test_no_corner_callout_on_pit_or_invalid_lap():
    for pit, inv in ((1, 0), (0, 1)):
        _, eng = engine_with(PROOF)
        eng.set_lap_state(pit, inv)
        assert exit_now(eng, bp=308) is None
        eng.set_lap_state(0, 0)
        assert exit_now(eng, bp=308) is not None


def test_no_order_block_reason_on_dirty_lap():
    _, eng = engine_with(PROOF)
    eng.set_lap_state(1, 0)
    assert eng._block_reason() is not None


def test_describe_suppressed_for_implausible_brake_delta():
    store, eng = engine_with(PROOF)
    best, cur = store.best(KEY), lap(300)
    assert eng._describe(C1, cur, best, 330.0, 300.0, 1.0) is not None  # 30 m
    assert eng._describe(C1, cur, best, 331.0, 300.0, 1.0) is None  # 31 m
    assert eng._describe(C1, cur, best, 260.0, 300.0, 1.0) is None  # 40 m early
