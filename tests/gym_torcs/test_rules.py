import pytest

from gym_torcs.rules import command, shift_gear


@pytest.mark.parametrize("gear, rpm, speed", [(4, 5200, 125), (5, 5700, 165), (6, 6000, 205)])
def test_downshift_before_high_gears_lose_power(gear, rpm, speed):
    assert shift_gear(gear, rpm, speed) == gear - 1


def test_hold_low_gears_through_slow_corners():
    assert shift_gear(2, 4000, 55) == 2
    assert shift_gear(3, 4200, 78) == 3
    assert shift_gear(2, 3000, 40) == 1


def test_wheelspin_does_not_trigger_a_premature_upshift_on_a_straight():
    sensors = {"gear": 1, "rpm": 8800, "speedX": 38}
    assert command(0, 1, sensors).gear == 1
    sensors["speedX"] = 65
    assert command(0, 1, sensors).gear == 2
    assert command(0, -0.5, sensors).gear == 1


@pytest.mark.parametrize("steer", [-0.5, 0.5])
def test_shift_out_of_first_sooner_under_hard_steering(steer):
    sensors = {"gear": 1, "rpm": 8800, "speedX": 38}
    assert command(steer, 1, sensors).gear == 2
    assert command(steer, 0.8, sensors).gear == 1
    assert shift_gear(2, 2800, 38, steer=steer) == 2
    assert shift_gear(2, 2800, 38, steer=steer, throttle=-0.5) == 1


def test_wheel_lockup_does_not_reverse_an_upshift_at_speed():
    assert shift_gear(3, 8600, 155) == 4
    assert shift_gear(4, 3000, 140, throttle=-0.5) == 4
    assert shift_gear(4, 5100, 125, throttle=-0.5) == 3


def test_rpm_only_calls_stay_within_forward_gears():
    assert shift_gear(0, 900) == 1
    assert shift_gear(1, 900) == 1
    assert shift_gear(6, 9000) == 6
    assert shift_gear(5, 4800) == 4
