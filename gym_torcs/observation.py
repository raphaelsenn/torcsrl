"""The state vector the agent sees.

====  ===================================================================
0-1   speed along the car's x, y axes
2-3   acceleration along the car's x, y axes
4     engine rpm
5     angle between the car and the track axis (clipped at ±30°)
6     trackPos / 1.2 (right edge ≈ -0.83, left edge ≈ 0.83)
7-25  distance to the track edge along TRACK_SENSOR_ANGLES
26    offset from tita's racing line
27-38 racing line curvature 0, 25, ..., 275 m ahead
39    sideslip angle (velocity direction relative to the car)
====  ===================================================================

Values are scaled to about [-1, 1] with the constants in constants.py.
The env adds noise and clips the result to [-1, 1].
"""

from __future__ import annotations

from math import atan2, hypot

import numpy as np

from gym_torcs.constants import (
    MAX_ACCEL,
    MAX_ANGLE,
    MAX_CURVATURE,
    MAX_LATERAL_SPEED,
    MAX_RPM,
    MAX_SIDESLIP,
    MAX_SPEED,
    MAX_TRACK,
    MIN_SPEED,
    TRACK_POS_SCALE,
)
from gym_torcs.core.client import Sensors
from gym_torcs.rules import racing_line_offset

STATE_SIZE = 40


def state_vector(s: Sensors, curvature: np.ndarray) -> np.ndarray:
    """State without noise or clipping. curvature holds the values at LOOKAHEAD_DISTANCES."""
    state = np.empty(STATE_SIZE, dtype=np.float32)
    vx, vy = s["speedX"], s["speedY"]
    state[:7] = (
        vx / MAX_SPEED,
        vy / MAX_LATERAL_SPEED,
        s["accelX"] / MAX_ACCEL,
        s["accelY"] / MAX_ACCEL,
        s["rpm"] / MAX_RPM * 2.0 - 1.0,
        s["angle"] / MAX_ANGLE,
        s["trackPos"] / TRACK_POS_SCALE,
    )
    state[7:26] = np.asarray(s["track"]) / (MAX_TRACK / 2.0) - 1.0
    state[26] = racing_line_offset(s)
    state[27:39] = np.asarray(curvature) / MAX_CURVATURE
    # Velocity direction is unreliable at a standstill.
    state[39] = atan2(vy, vx) / MAX_SIDESLIP if hypot(vx, vy) >= MIN_SPEED else 0.0
    return state
