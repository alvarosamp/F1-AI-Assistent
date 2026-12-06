"""Shared test helpers."""
import numpy as np

from engenheiro.laps import STEP_M, LapTrace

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
