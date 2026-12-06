from dataclasses import replace

import numpy as np

from engenheiro.laps import LapRecorder, LapTrace, ReferenceStore, reference_key
from engenheiro.packets import CarTelemetry, LapData, Session, Setup

LEN = 1000  # track length in m -> 200 bins


def tel(speed=200):
    return CarTelemetry(speed, 0.5, 0.0, 0.2, 0, 4, 9000, 0, 0, 0, (0,) * 4, (0,) * 4,
                        (0,) * 4, 90, (22.0,) * 4, (0,) * 4)


def lapd(dist, lap_num=1, last_ms=0, invalid=0, pit=0, delta_ms=5000):
    f = {n: 0 for n in LapData.__dataclass_fields__}
    f.update(last_lap_ms=last_ms, delta_front_ms=delta_ms, lap_distance=float(dist),
             lap_num=lap_num, pit_status=pit, lap_invalid=invalid)
    return LapData(**f)


SESSION = Session(0, 30, 25, 5, LEN, 10, 7, False)
SETUP = Setup(5, 7, 50, 50, -3.0, -1.0, 0.0, 0.1, 5, 5, 5, 5, 20, 40, 100, 55, 10,
              (22.0,) * 4, 0, 30.0)


def drive(rec, lap_num, last_ms=0, start=0, end=LEN, step=2, **kw):
    out = None
    for d in range(start, end, step):
        r = rec.feed(tel(100 + d // 10), lapd(d, lap_num, last_ms, **kw), SESSION, SETUP)
        out = out or r
    return out


def full_lap(rec, n, time_ms, **kw):
    """Drive lap n; closes the previous lap when the next one starts."""
    return drive(rec, n, last_ms=time_ms if n > 1 else 0, **kw)


def test_trace_resampled_every_5m():
    rec = LapRecorder()
    drive(rec, 1)
    trace = rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
    assert isinstance(trace, LapTrace)
    assert len(trace.distance_m) == 200
    assert np.allclose(np.diff(trace.distance_m), 5)
    assert trace.distance_m[0] == 0 and trace.distance_m[-1] == 995
    assert trace.time_ms == 90000 and trace.valid
    # speed grows with distance: 100 + d//10 sampled at bin start
    assert trace.speed_kph[10] == 100 + 50 // 10
    assert not np.isnan(trace.speed_kph).any()


def test_gaps_interpolated():
    rec = LapRecorder()
    # lap with a hole in 100..200 m
    rec = LapRecorder()
    for d in list(range(0, 100, 2)) + list(range(200, LEN, 2)):
        rec.feed(tel(d), lapd(d), SESSION, SETUP)
    trace = rec.feed(tel(), lapd(0, 2, 80000), SESSION, SETUP)
    assert not np.isnan(trace.speed_kph).any()
    assert 98 <= trace.speed_kph[30] <= 200


def test_negative_distance_ignored():
    rec = LapRecorder()
    assert rec.feed(tel(999), lapd(-203, 1), SESSION, SETUP) is None
    drive(rec, 1)
    trace = rec.feed(tel(), lapd(0, 2, 91000), SESSION, SETUP)
    assert trace is not None and not (trace.speed_kph == 999).any()


def test_backward_jump_discards_lap():
    rec = LapRecorder()
    drive(rec, 1, end=600)
    # jump back 300 m (flashback / reset) and continue at the same lap number
    drive(rec, 1, start=300)
    trace = rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
    assert trace is None  # restarted collecting at 300 m: incomplete


def test_flashback_event_discards_lap():
    rec = LapRecorder()
    drive(rec, 1, end=600)
    rec.on_event("FLBK")
    drive(rec, 1, start=600)
    assert rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP) is None


def test_incomplete_lap_returns_none():
    rec = LapRecorder()
    drive(rec, 1, start=400)  # joined mid-lap
    assert rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP) is None


def test_invalid_and_pit_laps_not_added():
    store = ReferenceStore()
    key = reference_key(SESSION, SETUP)
    for kw in ({"invalid": 1}, {"pit": 1}, {"delta_ms": 300}):
        rec = LapRecorder()
        drive(rec, 1, **kw)
        trace = rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
        assert trace is not None and not trace.valid
        store.add(key, trace)
    assert store.valid_count(key) == 0 and store.best(key) is None


def test_key_changes_with_setup_or_track():
    k = reference_key(SESSION, SETUP)
    assert k == reference_key(SESSION, replace(SETUP))
    assert k != reference_key(SESSION, replace(SETUP, front_wing=6))
    assert k != reference_key(replace(SESSION, track_id=8), SETUP)
    assert k[2] == "dry" and reference_key(replace(SESSION, weather=3), SETUP)[2] == "wet"


def test_best_is_fastest_valid():
    store = ReferenceStore()
    key = reference_key(SESSION, SETUP)
    z = np.zeros(200)
    mk = lambda t, v: LapTrace(np.arange(200) * 5.0, z, z, z, t, v)
    store.add(key, mk(92000, True))
    store.add(key, mk(90000, True))
    store.add(key, mk(85000, False))
    assert store.valid_count(key) == 2
    assert store.best(key).time_ms == 90000


def test_flashback_near_line_taints_lap():
    store = ReferenceStore()
    key = reference_key(SESSION, SETUP)
    rec = LapRecorder()
    drive(rec, 1, end=600)
    rec.on_event("FLBK")
    drive(rec, 1, start=50)  # rewound to ~50 m, finishes the lap
    trace = rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
    assert trace is not None and not trace.valid
    store.add(key, trace)
    assert store.valid_count(key) == 0


def test_backward_jump_near_line_taints_lap():
    rec = LapRecorder()
    drive(rec, 1, end=600)
    drive(rec, 1, start=50)
    trace = rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
    assert trace is not None and not trace.valid


def test_dirty_flag_cleared_after_close():
    rec = LapRecorder()
    drive(rec, 1, end=600)
    rec.on_event("FLBK")
    drive(rec, 1, start=50)
    rec.feed(tel(), lapd(0, 2, 90000), SESSION, SETUP)
    drive(rec, 2, start=2)
    assert rec.feed(tel(), lapd(0, 3, 91000), SESSION, SETUP).valid


def test_zero_lap_time_invalid():
    rec = LapRecorder()
    drive(rec, 1)
    trace = rec.feed(tel(), lapd(0, 2, 0), SESSION, SETUP)
    assert trace is not None and not trace.valid


def test_key_ignores_fuel_and_pins_digest():
    assert reference_key(SESSION, SETUP) == reference_key(SESSION, replace(SETUP, fuel_load=99.0))
    assert reference_key(SESSION, SETUP) != reference_key(SESSION, replace(SETUP, front_wing=6))
    assert reference_key(SESSION, SETUP) == (7, "c0b561ba8c768ae5", "dry")
