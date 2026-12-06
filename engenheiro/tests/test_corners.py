from pathlib import Path

import numpy as np
import pytest

from engenheiro.corners import (Corner, CornerMap, corner_metrics,
                                detect_corners)
from engenheiro.laps import STEP_M, LapTrace
from engenheiro.packets import (decode_car_telemetry, decode_lap_data,
                                parse_packet, read_capture)

N = 400  # 2000 m


def make_trace(corners, n=N, top=300.0, valid=True):
    """corners: list of (brake_start_m, apex_m, min_speed, brake_end_m or None).

    Speed falls linearly from `top` to min_speed between brake_start and
    apex, then recovers over 100 m. Brake is 1.0 from brake_start to apex.
    """
    d = np.arange(n) * float(STEP_M)
    v = np.full(n, top)
    br = np.zeros(n)
    th = np.ones(n)
    for bs, ap, vmin, _ in corners:
        for i, x in enumerate(d):
            if bs <= x <= ap:
                v[i] = min(v[i], top + (vmin - top) * (x - bs) / (ap - bs))
                br[i] = 1.0
                th[i] = 0.0
            elif ap < x <= ap + 100:
                v[i] = min(v[i], vmin + (top - vmin) * (x - ap) / 100)
                th[i] = 0.0 if x < ap + 20 else 1.0
    return LapTrace(d, v, br, th, 90000, valid)


THREE = [(300, 380, 80, None), (800, 880, 120, None), (1400, 1480, 60, None)]


def test_three_corners_detected():
    cs = detect_corners(make_trace(THREE))
    assert [c.number for c in cs] == [1, 2, 3]
    assert [c.brake_start_m for c in cs] == [300, 800, 1400]
    assert [c.apex_m for c in cs] == [380, 880, 1480]
    assert [c.min_speed_kph for c in cs] == [80, 120, 60]
    assert all(c.exit_m > c.apex_m for c in cs)


def test_chicane_is_two():
    # Two minima 60 m apart with speed recovering by 60 kph in between.
    t = make_trace([(300, 380, 80, None)])
    d = t.distance_m
    for i, x in enumerate(d):  # second dip right after the first apex
        if 380 < x <= 410:
            t.speed_kph[i] = 80 + 60 * (x - 380) / 30
            t.brake[i] = 0.0
        elif 410 < x <= 460:
            t.speed_kph[i] = 140 - 60 * (x - 410) / 50
            t.brake[i] = 1.0
        elif 460 < x <= 560:
            t.speed_kph[i] = 80 + 220 * (x - 460) / 100
            t.brake[i] = 0.0
    cs = detect_corners(t)
    assert [c.number for c in cs] == [1, 2]
    assert cs[1].apex_m == 460


def test_brake_gap_without_recovery_is_one():
    t = make_trace([(300, 380, 80, None)])
    for i, x in enumerate(t.distance_m):
        if 340 <= x < 350:  # brake released briefly, speed still falling
            t.brake[i] = 0.0
    assert len(detect_corners(t)) == 1


def test_lift_only_not_a_corner():
    t = make_trace([])
    for i, x in enumerate(t.distance_m):
        if 500 <= x <= 600:
            t.speed_kph[i] = 300 - 80 * (1 - abs(x - 550) / 50)
            t.throttle[i] = 0.0
    assert detect_corners(t) == []


def test_small_braking_is_not_a_corner():
    assert detect_corners(make_trace([(300, 380, 290, None)])) == []


def nums(m):
    return [(c.number, c.brake_start_m) for c in m.corners()]


def test_stable_numbering_across_laps():
    m = CornerMap()
    m.update(make_trace(THREE))
    # lap 2: corner 2 missing -> others keep 1 and 3 (plain 1..n would give 1,2)
    m.update(make_trace([(310, 385, 82, None), (1420, 1485, 62, None)]))
    assert [c.number for c in m.corners()] == [1, 3]
    m.update(make_trace([(295, 380, 79, None), (805, 885, 121, None),
                         (1395, 1480, 58, None)]))
    cs = m.corners()
    assert [c.number for c in cs] == [1, 2, 3]
    assert cs[0].brake_start_m == pytest.approx(295, abs=20)


def test_invalid_trace_not_learned():
    m = CornerMap()
    m.update(make_trace(THREE, valid=False))
    assert m.corners() == []


def test_extra_corner_gets_new_number_old_ones_stable():
    m = CornerMap()
    m.update(make_trace(THREE))
    four = [THREE[0], (550, 620, 100, None), THREE[1], THREE[2]]
    m.update(make_trace(four))
    assert nums(m) == [(1, 300), (4, 550), (2, 800), (3, 1400)]
    # extra corner keeps its number next lap; ref numbers never change
    m.update(make_trace(four))
    assert nums(m) == [(1, 300), (4, 550), (2, 800), (3, 1400)]
    m.update(make_trace(THREE))
    assert nums(m) == [(1, 300), (2, 800), (3, 1400)]


def test_equal_count_displaced_corner_is_new():
    m = CornerMap()
    m.update(make_trace(THREE))
    m.update(make_trace([THREE[0], (1000, 1080, 120, None), THREE[2]]))
    assert nums(m) == [(1, 300), (4, 1000), (3, 1400)]


def test_brake_zone_at_first_and_last_bin():
    d = np.arange(N) * float(STEP_M)
    v = np.full(N, 250.0)
    br = np.zeros(N)
    v[:10] = np.linspace(100, 250, 10)   # starts in a braking zone at index 0
    v[:4] = [150, 120, 100, 100]
    br[:4] = 1.0
    v[-6:] = np.linspace(250, 100, 6)    # brake zone reaching the last bin
    br[-6:] = 1.0
    cs = detect_corners(LapTrace(d, v, br, np.zeros(N), 1, True))
    assert [c.brake_start_m for c in cs][-1] == d[-6]
    assert cs[0].brake_start_m == 0.0
    assert len(corner_metrics(LapTrace(d, v, br, np.zeros(N), 1, True), cs)) == len(cs)


def test_nan_trace_creates_no_nan_corner():
    t = make_trace(THREE)
    t.speed_kph[int(380 / STEP_M)] = np.nan
    cs = detect_corners(t)
    assert all(np.isfinite(c.min_speed_kph) for c in cs)


def test_corner_metrics():
    t = make_trace(THREE)
    cs = detect_corners(t)
    ms = corner_metrics(t, cs)
    assert set(ms) == {1, 2, 3}
    c, m = cs[0], ms[1]
    assert m.brake_start_m == c.brake_start_m
    i = int(round(c.exit_m / STEP_M))
    assert m.exit_speed_kph == pytest.approx(t.speed_kph[i])
    # time = sum of 5 m / v over bins brake_start..exit
    lo = int(round(c.brake_start_m / STEP_M))
    exp = sum(STEP_M / (max(v, 1.0) / 3.6) for v in t.speed_kph[lo:i + 1]) * 1000
    assert m.corner_time_ms == pytest.approx(exp, abs=1)


DATA = Path(__file__).parent / "data" / "captura_10s.bin"
BIG = Path.home() / "captura.bin"


def trace_from_capture(path):
    """Pair telemetry (id 6) and lap data (id 2) by frame; bin by lap_distance."""
    lap_d, tel = {}, {}
    for _, raw in read_capture(path):
        p = parse_packet(raw)
        if p is None:
            continue
        h, body = p
        if h.packet_id == 2:
            lap_d[h.frame_id] = decode_lap_data(body, h.player_car_index).lap_distance
        elif h.packet_id == 6:
            tel[h.frame_id] = decode_car_telemetry(body, h.player_car_index)
    bins = {}
    for f, d in lap_d.items():
        if d >= 0 and f in tel:
            bins[int(d // STEP_M)] = (tel[f].speed_kph, tel[f].brake, tel[f].throttle)
    if len(bins) < 2:
        return None
    ks = np.array(sorted(bins))
    vals = np.array([bins[k] for k in ks], dtype=float)
    grid = np.arange(ks[0], ks[-1] + 1)
    cols = [np.interp(grid, ks, vals[:, i]) for i in range(3)]
    return LapTrace(grid * float(STEP_M), *cols, 0, True)


def _fixture_trace():
    t = trace_from_capture(DATA)
    if t is not None and detect_corners(t):
        return t
    if BIG.exists():
        return trace_from_capture(BIG)
    pytest.skip("no braking zone in captura_10s.bin and ~/captura.bin absent")


def test_fixture_lap_finds_corners():
    t = _fixture_trace()
    cs = detect_corners(t)
    assert len(cs) >= 1
    assert [c.number for c in cs] == list(range(1, len(cs) + 1))
    starts = [c.brake_start_m for c in cs]
    assert starts == sorted(starts)
