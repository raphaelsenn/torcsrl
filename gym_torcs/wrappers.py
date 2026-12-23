from __future__ import annotations

from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_torcs.core.server import TrackSpec


class TimedTrackSelectionWrapper(gym.Wrapper):
    """Cycle through ``tracks``, moving on after ``switch_every_steps`` steps.

    The switch happens on the next reset, so a running episode can finish.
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
            self.track_idx = self._next_track_index()
            self._steps_on_track = 0
            options["track"] = self.tracks[self.track_idx]
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        transition = self.env.step(action)
        self._steps_on_track += 1
        return transition

    def _next_track_index(self) -> int:
        return (self.track_idx + 1) % len(self.tracks)


class RandomTrackWrapper(TimedTrackSelectionWrapper):
    """Draw a track on the first reset and after each step interval.

    Set replace=False to visit every track once per shuffled cycle. Seed the
    first reset to reproduce the track order independently of sensor noise.
    """

    def __init__(
        self, env: gym.Env, tracks: Iterable[TrackSpec], switch_every_steps: int = 1, *, replace: bool = True
    ) -> None:
        super().__init__(env, tracks, switch_every_steps)
        self.replace = replace
        self._track_rng = np.random.default_rng()
        self._remaining: list[int] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._track_rng = np.random.default_rng(seed)
        return super().reset(seed=seed, options=options)

    def _next_track_index(self) -> int:
        if self.replace:
            return int(self._track_rng.integers(len(self.tracks)))
        if not self._remaining:
            self._remaining = self._track_rng.permutation(len(self.tracks)).tolist()
        return self._remaining.pop(0)


class ActionRepeatWrapper(gym.Wrapper):
    """Repeat each action ``repeats`` times and sum the rewards (TORCS runs at 50 Hz, so 2 -> 25 Hz).

    Stops when the episode ends and returns info from the last inner step.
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

    Adapted from https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/rl_zoo3/wrappers.py
    """

    def __init__(self, env: gym.Env, horizon_obs: int = 3, horizon_act: int = 2) -> None:
        super().__init__(env)
        obs_space, act_space = env.observation_space, env.action_space
        if not isinstance(obs_space, spaces.Box) or not isinstance(act_space, spaces.Box):
            raise TypeError("HistoryWrapper needs Box observation and action spaces.")
        if horizon_obs < 1 or horizon_act < 0:
            raise ValueError("horizon_obs must be positive and horizon_act must be nonnegative.")

        def bounds(obs: np.ndarray, act: np.ndarray) -> np.ndarray:
            return np.concatenate((np.tile(obs.ravel(), horizon_obs), np.tile(act.ravel(), horizon_act)))

        self.observation_space = spaces.Box(
            low=bounds(obs_space.low, act_space.low),
            high=bounds(obs_space.high, act_space.high),
            dtype=np.float32,
        )
        self._observations = np.empty((horizon_obs, *obs_space.shape), dtype=np.float32)
        self._actions = np.empty((horizon_act, *act_space.shape), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        # Fill the history with the first observation. Zeros would look like a parked car,
        # which is wrong when the episode starts at speed.
        self._observations[:] = obs
        self._actions[:] = 0.0
        return self._history(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._observations[:-1] = self._observations[1:]
        self._observations[-1] = obs
        if len(self._actions):
            self._actions[:-1] = self._actions[1:]
            self._actions[-1] = action
        return self._history(), reward, terminated, truncated, info

    def _history(self) -> np.ndarray:
        # Replay buffers may keep this snapshot after the next step.
        return np.concatenate((self._observations, self._actions), axis=None)
