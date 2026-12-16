import pytest

from gym_torcs.constants import TRACK_SENSOR_ANGLES
from gym_torcs.core.client import Action


class TestTorcsClient:
    def test_client_exchanges_actions_and_sensors(self, env):
        _, start = env.reset()
        client = env.client

        for _ in range(20):
            client.send(Action(accel=1.0))
            sensors = client.receive(timeout=1)

        assert sensors["curLapTime"] > start["current_lap_time"]
        assert sensors["speedX"] > start["speed"]
        assert sensors["gear"] == 1
        assert len(sensors["track"]) == len(TRACK_SENSOR_ANGLES)
        assert len(sensors["wheelSpinVel"]) == 4

    def test_client_can_continue_after_a_short_timeout(self, env):
        env.reset()
        client = env.client

        # TORCS waits for our next action before sending another reading.
        with pytest.raises(TimeoutError, match="No sensor data"):
            client.receive(timeout=0.01)

        client.send(Action())
        assert client.receive(timeout=1)["curLapTime"] > 0
