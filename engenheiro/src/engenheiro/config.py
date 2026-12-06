"""Adjustable thresholds for the rule engine."""

# --- State warnings (work without lap history) ---
TYRE_SURFACE_MAX_C = 105      # car guide value
BRAKE_TEMP_MAX_C = 1000       # placeholder to calibrate
FUEL_LAPS_WARN = 3
STATE_COOLDOWN_S = 20         # min seconds between two warnings of the same kind

# --- Orders ("brake later") ---
ORDER_MIN_PROOF_LAPS = 3
ORDER_FRACTION = 0.3
ORDER_MAX_M = 5
ORDER_REPEAT_LAPS = 2
PROOF_WINDOW_LAPS = 10        # proof uses only the last N valid laps per corner

# --- Describe / matching ---
MIN_BRAKE_DELTA_M = 3         # smaller brake-point deltas are noise (also "already equal")
MIN_EXIT_DELTA_KPH = 3        # smaller exit-speed deltas are noise
BRAKE_ON = 0.30               # same brake threshold as corner detection
BRAKE_SEARCH_M = 60           # look for the lap's brake point this far before the corner's
BRAKE_LATE_SEARCH_M = 15      # brake off at the corner's brake_start_m: look for the onset only this far after it
BRAKE_SEPARATE_GAP_M = 5      # an earlier brake run counts as another corner only if it ends > 5 m before brake_start_m
BRAKE_STRUCTURE_MATCH_M = 10  # dropped earlier runs must match across compared laps within this distance

# --- Application ---
# Orders ("brake later") are OFF by default: they need calibration on real laps
# (an asymmetric-chicane window-edge case in the order proof is parked).
# Enable with `python -m engenheiro live --orders`.
ORDERS_ENABLED = False

# _describe never reports a brake-point delta larger than this (m): beyond it the
# brake point is almost surely a wrong window-edge detection.
MAX_DESCRIBE_BRAKE_DELTA_M = 30
