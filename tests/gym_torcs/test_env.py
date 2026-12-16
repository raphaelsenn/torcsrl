import csv

import numpy as np
import pytest

from gym_torcs import TrackSpec
from gym_torcs.constants import LOOKAHEAD_DISTANCES, MAX_SPEED, OFF_TRACK_LIMIT, STALL_GRACE_STEPS


class TestTorcsEnv:
    def test_grid_start_without_a_racing_line(self, env):
        env.random_start = 1
        obs, info = env.reset()

        assert info["track"] == {"name": "michigan", "category": "oval"}
        assert info["current_lap_time"] >= 0
        assert info["episode_steps"] == 0
        assert info["track_length"] is None
        assert not info["random_start"]
        assert env.observation_space.contains(obs)
        assert np.any(obs[-len(LOOKAHEAD_DISTANCES):])
        assert env.action_space.contains(info["expert_action"])

    def test_reset_switches_tracks_and_keeps_the_selection(self, env):
        _, start = env.reset()
        _, road = env.reset(options={"track": TrackSpec("forza")})
        _, again = env.reset()

        assert road["track"] == again["track"] == {"name": "forza", "category": "road"}
        assert road["position_x"] != start["position_x"]

    def test_accelerating_earns_progress_and_braking_slows_the_car(self, env):
        _, start = env.reset()
        for _ in range(70):
            obs, reward, terminated, truncated, info = env.step([0, 1])

        assert not terminated and not truncated
        assert info["distance_raced"] > start["distance_raced"]
        assert info["speed"] > start["speed"]
        assert obs[0] == pytest.approx(info["speed"] / MAX_SPEED)
        assert reward > 0

        for _ in range(10):
            _, _, _, _, braking = env.step([0, -1])
        assert braking["speed"] < info["speed"]

    def test_idling_past_the_grace_period_stalls(self, env):
        env.reset()
        for _ in range(STALL_GRACE_STEPS):
            _, _, terminated, truncated, _ = env.step([0, 0])
            assert not terminated and not truncated

        _, reward, terminated, truncated, info = env.step([0, 0])
        assert terminated and not truncated
        assert info["end_reason"] == "stalled"
        assert reward == env.stall_reward

    @pytest.mark.parametrize("steer, reason", [(1, "backwards"), (-1, "crashed"), (0.5, "off_track")])
    def test_losing_control_ends_the_episode(self, env, steer, reason):
        env.reset()
        for _ in range(500):
            _, reward, terminated, truncated, info = env.step([steer, 1])
            if terminated or truncated:
                break

        assert terminated and not truncated
        assert info["end_reason"] == reason
        assert reward == env.failure_reward
        if reason == "off_track":
            assert abs(info["track_position"]) > OFF_TRACK_LIMIT
        if reason == "crashed":
            assert info["damage_delta"] > 0

    def test_step_limit_truncates_a_running_episode(self, env):
        env.max_steps = 1
        _, info = env.reset()
        _, _, terminated, truncated, info = env.step(info["expert_action"])

        assert truncated and not terminated
        assert info["end_reason"] == "max_steps"

    def test_expert_completes_a_lap(self, env):
        _, info = env.reset()
        for _ in range(env.max_steps):
            _, _, terminated, truncated, info = env.step(info["expert_action"])
            if terminated or truncated:
                break

        assert truncated and not terminated
        assert info["end_reason"] == "lap_completed"
        assert info["laps_completed"] == 1
        assert info["lap_time"] > 0

    def test_end_of_race_returns_the_last_observation(self, env):
        env.laps = 1
        env.truncate_on_lap = False
        obs, info = env.reset()
        for _ in range(env.max_steps):
            previous = obs
            obs, reward, terminated, truncated, info = env.step(info["expert_action"])
            if terminated or truncated:
                break

        assert truncated and not terminated
        assert info["end_reason"] == "race_over"
        assert reward == 0
        np.testing.assert_array_equal(obs, previous)
        assert env.client is None

    def test_random_start_uses_a_recorded_racing_line(self, env):
        env.truncate_on_lap = False
        _, info = env.reset()
        path = env.racing_line_dir / f"{env.track.name}.csv"
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["x", "y", "distFromStart"])
            while info["laps_completed"] < 2:
                _, _, terminated, truncated, info = env.step(info["expert_action"])
                assert not terminated and not truncated
                writer.writerow([info["position_x"], info["position_y"], info["distance_from_start"]])

        env.close()  # Reload the newly recorded line.
        env.random_start = 1
        _, info = env.reset(seed=0)

        assert info["random_start"]
        assert 0 < info["distance_raced"] < info["track_length"]
        assert info["episode_steps"] == 0

    def test_close_releases_the_simulator_and_allows_a_restart(self, env):
        env.reset()
        process = env.server.process
        socket = env.client.sock

        env.close()
        env.close()

        assert process.poll() is not None
        assert socket.fileno() == -1
        with pytest.raises(RuntimeError, match="reset"):
            env.step([0, 0])
        _, info = env.reset()
        assert info["episode_steps"] == 0
