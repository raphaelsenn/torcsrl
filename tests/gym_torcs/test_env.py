from unittest.mock import Mock

import numpy as np
import pytest

from gym_torcs import TorcsEnv, TrackSpec
from gym_torcs.constants import FAILURE_REWARD, MAX_SPEED, STALL_GRACE_STEPS, STALL_REWARD
from gym_torcs.core.client import Action
from tests.conftest import make_sensors


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    """Run the real environment with a fake server and sensor readings."""
    client = Mock()
    client.receive.return_value = make_sensors()
    monkeypatch.setattr("gym_torcs.env.TorcsServer", Mock())
    monkeypatch.setattr("gym_torcs.env.TorcsClient", Mock(return_value=client))
    return client


class TestTorcsEnv:
    def test_reset_switches_tracks_and_keeps_the_selection(self) -> None:
        env = TorcsEnv()
        _, info = env.reset()
        assert info["track"] == {"name": "michigan", "category": "oval"}

        forza = TrackSpec("forza")
        _, info = env.reset(options={"track": forza})
        assert info["track"] == {"name": "forza", "category": "road"}
        env.server.start.assert_called_with(forza, env.laps)

        _, info = env.reset()
        assert info["track"]["name"] == "forza"

    def test_reset_waits_for_the_start_countdown(self, fake_client) -> None:
        env = TorcsEnv()
        fake_client.receive.side_effect = [make_sensors(curLapTime=-0.5), make_sensors(curLapTime=0.0)]

        _, info = env.reset()

        assert info["current_lap_time"] == 0.0
        assert info["episode_steps"] == 0

    def test_throttle_accelerates_or_brakes(self) -> None:
        env = TorcsEnv()
        env.reset()

        env.step([0.25, 0.5])
        env.client.send.assert_called_with(Action(steer=0.25, accel=0.5, gear=3))

        env.step([0.0, -0.75])
        env.client.send.assert_called_with(Action(brake=0.75, gear=3))

    def test_driving_on_the_racing_line_rewards_speed(self) -> None:
        env = TorcsEnv(observation_noise=0.0)
        env.reset()
        env.client.receive.return_value = make_sensors(speedX=MAX_SPEED / 2)

        obs, reward, terminated, truncated, info = env.step([0.0, 1.0])

        assert env.observation_space.contains(obs)
        assert obs[0] == 0.5
        assert reward == 0.5
        assert not terminated and not truncated
        assert info["end_reason"] is None

    def test_kerbs_are_allowed_but_leaving_the_track_ends_the_episode(self) -> None:
        env = TorcsEnv()
        env.reset()

        env.client.receive.return_value = make_sensors(trackPos=1.05, track=[-1.0] * 19)
        _, _, terminated, _, _ = env.step([0.0, 1.0])
        assert not terminated

        env.client.receive.return_value = make_sensors(trackPos=1.5)
        _, reward, terminated, truncated, info = env.step([0.0, 1.0])
        assert terminated and not truncated
        assert reward == FAILURE_REWARD
        assert info["end_reason"] == "off_track"

    def test_crashing_ends_the_episode(self) -> None:
        env = TorcsEnv()
        env.reset()
        env.client.receive.return_value = make_sensors(damage=10.0)

        _, reward, terminated, truncated, info = env.step([0.0, 1.0])

        assert terminated and not truncated
        assert reward == FAILURE_REWARD
        assert info["end_reason"] == "crashed"

    def test_standing_still_is_only_allowed_at_the_start(self) -> None:
        env = TorcsEnv()
        env.reset()
        env.client.receive.return_value = make_sensors(speedX=0.0)

        for _ in range(STALL_GRACE_STEPS):
            _, _, terminated, _, _ = env.step([0.0, 0.0])
            assert not terminated

        _, reward, terminated, _, info = env.step([0.0, 0.0])
        assert terminated
        assert reward == STALL_REWARD
        assert info["end_reason"] == "stalled"

    def test_finishing_a_lap_truncates_the_episode(self) -> None:
        env = TorcsEnv()
        env.reset()
        env.client.receive.return_value = make_sensors(lastLapTime=95.3)

        _, _, terminated, truncated, info = env.step([0.0, 1.0])

        assert truncated and not terminated
        assert info["end_reason"] == "lap_completed"
        assert info["laps_completed"] == 1
        assert info["lap_time"] == 95.3

    def test_reaching_the_step_limit_truncates_the_episode(self) -> None:
        env = TorcsEnv(max_steps=1)
        env.reset()

        _, _, terminated, truncated, info = env.step([0.0, 1.0])

        assert truncated and not terminated
        assert info["end_reason"] == "max_steps"

    def test_timeout_returns_the_last_observation_and_disconnects(self) -> None:
        env = TorcsEnv()
        first, _ = env.reset()
        env.client.receive.side_effect = TimeoutError

        obs, reward, terminated, truncated, info = env.step([0.0, 1.0])

        assert np.array_equal(obs, first)
        assert reward == 0.0
        assert truncated and not terminated
        assert info["end_reason"] == "torcs_timeout"
        assert env.client is None
