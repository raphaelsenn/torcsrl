from __future__ import annotations

from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_torcs.core.server import TrackSpec


class TimedTrackSelectionWrapper(gym.Wrapper):
    """Cycle through ``tracks``, moving on after ``switch_every_steps`` steps.

    A running episode is never interrupted; the switch happens on the next reset.
    """

    def __init__(self, env: gym.Env, tracks: Iterable[TrackSpec], switch_every_steps: int) -> None:
        super().__init__(env)
        self.tracks = tuple(tracks)
        if not self.tracks:
            raise ValueError("At least one track is required.")
        if switch_every_steps <= 0:
            raise ValueError("switch_every_steps must be positive.")

        self.switch_every_steps = switch_every_steps
        self.track_idx = -1
        self._steps_on_track = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        if self.track_idx < 0 or self._steps_on_track >= self.switch_every_steps:
            self.track_idx = (self.track_idx + 1) % len(self.tracks)
            self._steps_on_track = 0
            options["track"] = self.tracks[self.track_idx]
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        self._steps_on_track += 1
        return self.env.step(action)


class PrioTrackWrapper(gym.Wrapper):
    """Every ``switch_every_steps`` steps, sample a new track, preferring tracks the agent fails on.

    Each track is first driven once, in order. Then track i is drawn with probability

        p_i = uniform_share / N + (1 - uniform_share) * score_i / sum(scores)

    The score is a moving average of the failure rate (terminations per step) on the track:

        score = (1 - ema) * score + ema * failure_rate

    A higher ``uniform_share`` visits easy tracks more often. A higher ``ema`` reacts faster
    to new results but is noisier.

    A running episode is never interrupted; the switch happens on the next reset.
    """

    def __init__(
        self,
        env: gym.Env,
        tracks: Iterable[TrackSpec],
        switch_every_steps: int,
        uniform_share: float = 0.5,
        ema: float = 0.5,
    ) -> None:
        super().__init__(env)
        self.tracks = tuple(tracks)
        if not self.tracks:
            raise ValueError("At least one track is required.")
        if switch_every_steps <= 0:
            raise ValueError("switch_every_steps must be positive.")
        if not 0.0 <= uniform_share <= 1.0:
            raise ValueError("uniform_share must be in [0, 1].")
        if not 0.0 < ema <= 1.0:
            raise ValueError("ema must be in (0, 1].")

        self.switch_every_steps = switch_every_steps
        self.uniform_share = uniform_share
        self.ema = ema
        self.track_idx = -1
        self.scores = np.full(len(self.tracks), np.nan)     # nan = not driven yet
        self._rng = np.random.default_rng()
        self._steps_on_track = 0
        self._failures_on_track = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = dict(options or {})
        if self.track_idx < 0:
            options["track"] = self._select_track()
        elif self._steps_on_track >= self.switch_every_steps:
            self._update_score()
            options["track"] = self._select_track()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps_on_track += 1
        self._failures_on_track += int(terminated)
        return obs, reward, terminated, truncated, info

    def probabilities(self) -> np.ndarray:
        """Chance of each track to be drawn next. Only valid once every track has a score."""
        uniform = np.full(len(self.tracks), 1.0 / len(self.tracks))
        total = self.scores.sum()
        if total == 0.0:    # no failures anywhere
            return uniform
        return self.uniform_share * uniform + (1.0 - self.uniform_share) * self.scores / total

    def _update_score(self) -> None:
        failure_rate = self._failures_on_track / self._steps_on_track
        score = self.scores[self.track_idx]
        if np.isnan(score):
            score = failure_rate
        self.scores[self.track_idx] = (1.0 - self.ema) * score + self.ema * failure_rate

    def _select_track(self) -> TrackSpec:
        not_driven = np.flatnonzero(np.isnan(self.scores))
        if not_driven.size > 0:
            self.track_idx = int(not_driven[0])
        else:
            self.track_idx = int(self._rng.choice(len(self.tracks), p=self.probabilities()))
        self._steps_on_track = 0
        self._failures_on_track = 0
        return self.tracks[self.track_idx]


class ActionRepeatWrapper(gym.Wrapper):
    """Repeat each action ``repeats`` times and sum the rewards (TORCS runs at 50 Hz, so 2 -> 25 Hz).

    Stops early when the episode ends during a repeat; info is from the last inner step.
    """

    def __init__(self, env: gym.Env, repeats: int) -> None:
        super().__init__(env)
        if repeats <= 0:
            raise ValueError("repeats must be positive.")
        self.repeats = repeats

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeats):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class HistoryWrapper(gym.Wrapper):
    """Observe the last ``horizon_obs`` observations and ``horizon_act`` actions, oldest first.

    Adapted from the HistoryWrapper of rl-baselines3-zoo.
    """

    def __init__(self, env: gym.Env, horizon_obs: int = 3, horizon_act: int = 2) -> None:
        super().__init__(env)
        obs_space, act_space = env.observation_space, env.action_space
        if not isinstance(obs_space, spaces.Box) or not isinstance(act_space, spaces.Box):
            raise TypeError("HistoryWrapper needs Box observation and action spaces.")

        self.observation_space = spaces.Box(
            low=np.concatenate([np.tile(obs_space.low, horizon_obs), np.tile(act_space.low, horizon_act)]),
            high=np.concatenate([np.tile(obs_space.high, horizon_obs), np.tile(act_space.high, horizon_act)]),
            dtype=np.float32,
        )
        self._observations = np.zeros((horizon_obs, *obs_space.shape), dtype=np.float32)
        self._actions = np.zeros((horizon_act, *act_space.shape), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        # Fill the history with the first observation. Zeros would look like a parked car,
        # which is wrong when the episode starts at speed.
        self._observations[:] = obs
        self._actions[:] = 0.0
        return self._history(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._observations = np.roll(self._observations, -1, axis=0)
        self._observations[-1] = obs
        self._actions = np.roll(self._actions, -1, axis=0)
        self._actions[-1] = action
        return self._history(), reward, terminated, truncated, info

    def _history(self) -> np.ndarray:
        return np.concatenate([self._observations.ravel(), self._actions.ravel()])
