import numpy as np

from gym_torcs import (
    ActionRepeatWrapper,
    HistoryWrapper,
    PrioTrackWrapper,
    TimedTrackSelectionWrapper,
    TrackSpec,
)
from gym_torcs.constants import TRACK_CATEGORIES
from tests.conftest import ACTION_DIM, OBS_DIM, FakeEnv

TRACKS = [TrackSpec(name) for name in TRACK_CATEGORIES]
IDLE = np.zeros(ACTION_DIM, dtype=np.float32)


class TestTimedTrackSelectionWrapper:
    def test_selects_every_track_in_order_then_starts_over(self) -> None:
        env = TimedTrackSelectionWrapper(FakeEnv(), TRACKS, switch_every_steps=1)

        for track in [*TRACKS, TRACKS[0]]:
            _, info = env.reset()
            assert info["options"]["track"] == track
            env.step(IDLE)

    def test_counts_steps_across_episodes_and_switches_only_on_reset(self) -> None:
        env = TimedTrackSelectionWrapper(FakeEnv(), TRACKS, switch_every_steps=2)
        env.reset()
        env.step(IDLE)

        _, info = env.reset()
        assert "track" not in info["options"]

        env.step(IDLE)
        assert env.track_idx == 0
        _, info = env.reset()
        assert info["options"]["track"] == TRACKS[1]


class TestPrioTrackWrapper:
    def test_visits_every_track_once_before_sampling(self) -> None:
        env = PrioTrackWrapper(FakeEnv(), TRACKS, switch_every_steps=1)

        for track in TRACKS:
            _, info = env.reset()
            assert info["options"]["track"] == track
            env.step(IDLE)

        env.reset()
        np.testing.assert_allclose(env.probabilities(), 1 / len(TRACKS))

    def test_revisits_the_only_track_where_the_car_crashed(self) -> None:
        class CrashOnSecondTrack(FakeEnv):
            def step(self, action):
                obs, reward, _, truncated, info = super().step(action)
                return obs, reward, self.resets == 2, truncated, info

        tracks = [TrackSpec("forza"), TrackSpec("aalborg"), TrackSpec("michigan")]
        env = PrioTrackWrapper(CrashOnSecondTrack(), tracks, switch_every_steps=1, uniform_share=0)

        for track in tracks:
            _, info = env.reset()
            assert info["options"]["track"] == track
            env.step(IDLE)

        _, info = env.reset()
        assert info["options"]["track"] == TrackSpec("aalborg")


class TestHistoryWrapper:
    def test_reset_repeats_the_first_observation_and_clears_actions(self) -> None:
        car = FakeEnv()
        first, _ = car.reset(seed=0)
        env = HistoryWrapper(car, horizon_obs=2, horizon_act=1)
        env.reset()
        env.step([1.0, 0.0, 0.0])

        history, _ = env.reset(seed=0)

        assert np.array_equal(history, np.concatenate([first, first, IDLE]))

    def test_keeps_the_last_two_observations_and_actions_oldest_first(self) -> None:
        env = HistoryWrapper(FakeEnv(), horizon_obs=2, horizon_act=2)
        env.reset()
        left = [0.5, 0.0, 0.0]
        right = [-0.5, 0.0, 0.0]

        previous, *_ = env.step(left)
        history, *_ = env.step(right)

        assert np.array_equal(history[:OBS_DIM], previous[OBS_DIM:2 * OBS_DIM])
        assert history[2 * OBS_DIM:].tolist() == left + right


class TestActionRepeatWrapper:
    def test_sums_rewards_and_stops_when_the_episode_ends(self) -> None:
        env = ActionRepeatWrapper(FakeEnv(episode_length=2), repeats=4)
        env.reset()

        _, reward, _, truncated, _ = env.step([1.0, 0.0, 0.0])

        assert truncated
        assert reward == -2.0
