import numpy as np
import pytest
from gymnasium.wrappers import RecordEpisodeStatistics

from gym_torcs import (
    ActionRepeatWrapper,
    HistoryWrapper,
    RandomTrackWrapper,
    TimedTrackSelectionWrapper,
    TrackSpec,
)

TRACKS = [TrackSpec("michigan"), TrackSpec("forza")]


class TestTimedTrackSelectionWrapper:
    def test_timed_selection_counts_steps_across_episodes_and_cycles(self, env):
        wrapped = TimedTrackSelectionWrapper(env, TRACKS, switch_every_steps=2)

        for track, steps in [("michigan", 1), ("michigan", 1), ("forza", 3), ("michigan", 1)]:
            _, info = wrapped.reset()
            assert info["track"]["name"] == track
            for _ in range(steps):
                *_, info = wrapped.step(info["expert_action"])
                assert env.track.name == track


class TestRandomTrackWrapper:
    def test_random_selection_is_independent_of_observation_noise(self, env):
        env.observation_noise = 0.01
        wrapped = RandomTrackWrapper(env, TRACKS)
        expected = np.random.default_rng(1).choice(TRACKS, size=4)

        for i, track in enumerate(expected):
            _, info = wrapped.reset(seed=1 if i == 0 else None)
            assert info["track"]["name"] == track.name
            *_, info = wrapped.step(info["expert_action"])
            assert info["episode_steps"] == 1


class TestHistoryWrapper:
    def test_history_keeps_observations_and_actions_oldest_first(self, env):
        size = env.observation_space.shape[0]
        wrapped = HistoryWrapper(env, horizon_obs=2, horizon_act=2)
        wrapped.reset()

        first, *_ = wrapped.step([0.25, 1])
        second, *_ = wrapped.step([-0.25, 0.5])

        assert wrapped.observation_space.contains(second)
        assert not np.shares_memory(first, second)
        np.testing.assert_array_equal(second[:size], first[size:2 * size])
        np.testing.assert_array_equal(first[-4:], [0, 0, 0.25, 1])
        np.testing.assert_array_equal(second[-4:], [0.25, 1, -0.25, 0.5])

    def test_reset_fills_history_with_the_new_start_and_clears_actions(self, env):
        size = env.observation_space.shape[0]
        wrapped = HistoryWrapper(env, horizon_obs=2, horizon_act=1)
        start, info = wrapped.reset()
        wrapped.step(info["expert_action"])

        history, _ = wrapped.reset(options={"track": TrackSpec("forza")})

        assert not np.array_equal(history[:size], start[:size])
        np.testing.assert_array_equal(history[:size], history[size:2 * size])
        np.testing.assert_array_equal(history[-2:], [0, 0])


class TestActionRepeatWrapper:
    def test_action_repeat_sums_rewards_and_stops_at_the_step_limit(self, env):
        env.max_steps = 6
        wrapped = ActionRepeatWrapper(RecordEpisodeStatistics(env), repeats=4)
        _, info = wrapped.reset()

        _, first, terminated, truncated, info = wrapped.step(info["expert_action"])
        assert not terminated and not truncated
        assert info["episode_steps"] == 4

        _, second, terminated, truncated, info = wrapped.step(info["expert_action"])
        assert truncated and not terminated
        assert info["episode_steps"] == 6
        assert first + second == pytest.approx(info["episode"]["r"])
