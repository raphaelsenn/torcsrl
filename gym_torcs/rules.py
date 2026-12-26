"""Reward, failures, laps, the tita expert and gear shifting."""

from __future__ import annotations

from math import cos, sin

import numpy as np

from gym_torcs.constants import MAX_SPEED, MIN_SPEED, OFF_TRACK_LIMIT, STALL_GRACE_STEPS
from gym_torcs.core.client import Action, Sensors


# Stock SCR car (car1-trb1), from the 2→1 shift through 6→5.
# The closer ratios in the high gears let us downshift sooner without over-revving.
DOWNSHIFT_RPM = (3500, 3500, 5500, 6000, 6200)
UPSHIFT_RPM = 8500
SHIFT_MARGIN_KMH = 10


def racing_line_offset(s: Sensors) -> float:
    """Signed distance from tita's racing line, in track widths (trackPos spans 2 per width)."""
    return (s["trackPos"] - s["titaLineTrackPos"]) / 2.0


def progress_reward(s: Sensors) -> float:
    """Reward forward progress and reduce it as the car strays from tita's line.

    Adapted from Formula RL, Eq. 5 (https://arxiv.org/abs/2104.11106).
    Here the heading penalty is symmetric and the line offset scales progress.
    """
    heading = cos(s["angle"]) - abs(sin(s["angle"]))
    return float(s["speedX"] / MAX_SPEED * heading * (1.0 - abs(racing_line_offset(s))))


def failure(s: Sensors, prev: Sensors, steps: int) -> str | None:
    """Why the episode failed in this step, or None."""
    if s["damage"] > prev["damage"]:
        return "crashed"
    if abs(s["trackPos"]) > OFF_TRACK_LIMIT:
        return "off_track"
    if cos(s["angle"]) < 0.0:
        return "backwards"
    if steps > STALL_GRACE_STEPS and s["speedX"] < MIN_SPEED:
        return "stalled"
    return None


def lap_completed(s: Sensors, prev: Sensors) -> bool:
    # lastLapTime stays the same until the next lap is done, so look for a change.
    return s["lastLapTime"] > 0.0 and s["lastLapTime"] != prev["lastLapTime"]


def expert_action(s: Sensors) -> np.ndarray:
    """What tita would do, as [steer, throttle]."""
    return np.array([s["titaSteer"], s["titaGas"] - s["titaBrake"]], dtype=np.float32)


def command(steer: float, throttle: float, prev: Sensors) -> Action:
    """Turn [steer, throttle] into an SCR command."""
    return Action(
        steer=steer,
        accel=max(throttle, 0.0),
        brake=max(-throttle, 0.0),
        gear=shift_gear(
            int(prev["gear"]), prev["rpm"], prev.get("speedX"), steer=steer, throttle=throttle
        ),
    )


def shift_gear(
    gear: int, rpm: float, speed_kmh: float | None = None, *, steer: float = 0.0, throttle: float = 1.0
) -> int:
    """Shift one gear at a time, checking road speed against wheelspin and lockup."""
    if gear < 1:
        return 1
    if gear > 6:
        return 6

    # Near full throttle in a tight turn, favor second to limit rear wheelspin.
    first_shift = 35 if throttle >= 0.98 and abs(steer) >= 0.5 else 55
    min_upshift_kmh = (first_shift, 100, 145, 190, 230)
    if gear < 6 and throttle >= 0 and rpm > UPSHIFT_RPM:
        if speed_kmh is None or speed_kmh >= min_upshift_kmh[gear - 1]:
            return gear + 1

    # Leave a speed gap so a momentary RPM dip cannot undo the last upshift.
    if gear > 1 and rpm < DOWNSHIFT_RPM[gear - 2]:
        if speed_kmh is None or speed_kmh < min_upshift_kmh[gear - 2] - SHIFT_MARGIN_KMH:
            return gear - 1
    return gear
