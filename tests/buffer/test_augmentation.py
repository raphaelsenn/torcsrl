"""Replay tests using only synthetic transitions."""

import numpy as np
import pytest
import torch

from gym_torcs.augmentation import RandomMirror
from gym_torcs.observation import STATE_SIZE, state_vector
from torcsrl.buffers.lap_replay_buffer import LapReplayBuffer
from torcsrl.buffers.n_step.lap_replay_buffer import NStepLapReplayBuffer
from torcsrl.buffers.n_step.replay_buffer import NStepReplayBuffer
from torcsrl.buffers.replay_buffer import ReplayBuffer


def history(side, start):
    """Build three independent frames and three commands for either side of the road."""
    frames = []
    for i in range(start, start + 3):
        sensors = dict(
            speedX=120 + i, speedY=side * i, accelX=-i, accelY=side * i, rpm=6000 + i,
            angle=side * 0.02 * i, trackPos=side * 0.1 * i, titaLineTrackPos=side * 0.05,
            track=np.arange(19)[::side] + i, yawRate=side * 0.1 * i,
        )
        frames.append(state_vector(sensors, side * np.linspace(-0.02, 0.03, 12) * i / 4))
    actions = [side * 0.1, 0.8, side * -0.2, -0.3, side * 0.3, 0.9]
    return np.concatenate([*frames, np.array(actions, dtype=np.float32)])


@pytest.mark.parametrize("buffer_cls", [ReplayBuffer, LapReplayBuffer, NStepReplayBuffer, NStepLapReplayBuffer])
def test_mirror_on_sample_preserves_storage_and_metadata(buffer_cls):
    obs, obs_next = history(1, 1), history(1, 2)
    action = np.array([0.25, -0.75], dtype=np.float32)
    buffer = buffer_cls(len(obs), 2, capacity=1, batch_size=1, augmentation=RandomMirror(p=1))
    steps = (3,) if isinstance(buffer, NStepReplayBuffer) else ()
    buffer.push(obs, action, -100, obs_next, True, *steps)

    states, actions, rewards, next_states, dones, *extra = buffer.sample()
    np.testing.assert_array_equal(states[0], history(-1, 1))
    np.testing.assert_array_equal(next_states[0], history(-1, 2))
    np.testing.assert_array_equal(actions[0], [-0.25, -0.75])
    assert rewards.item() == -100 and dones.item() == 1
    assert tuple(t.item() for t in extra) == steps

    buffer.augmentation = None
    states, actions, _, next_states, *_ = buffer.sample()
    np.testing.assert_array_equal(states[0], obs)
    np.testing.assert_array_equal(next_states[0], obs_next)
    np.testing.assert_array_equal(actions[0], action)


def test_random_mask_is_shared_across_each_transition():
    mirror = RandomMirror(p=0.5, horizon_obs=2, horizon_act=1)
    obs = torch.arange(1, 2 * STATE_SIZE + 3, dtype=torch.float32).repeat(64, 1)
    actions = torch.tensor([[0.5, 0.75]]).repeat(64, 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        states, commands, next_states = mirror(obs, actions, obs + 100)

    flipped = commands[:, 0] < 0
    assert flipped.any() and (~flipped).any()
    torch.testing.assert_close(commands[:, 1], actions[:, 1])
    for result, original in [(states, obs), (next_states, obs + 100)]:
        torch.testing.assert_close(result[~flipped], original[~flipped])
        torch.testing.assert_close(result[flipped, 1], -original[flipped, 1])
        torch.testing.assert_close(result[flipped, STATE_SIZE + 5], -original[flipped, STATE_SIZE + 5])
        torch.testing.assert_close(result[flipped, -2], -original[flipped, -2])
        torch.testing.assert_close(result[flipped, -1], original[flipped, -1])


def test_mirrored_priority_updates_use_original_indices():
    mirror = RandomMirror(p=1, horizon_obs=1, horizon_act=0)
    buffer = LapReplayBuffer(STATE_SIZE, 2, capacity=8, batch_size=4, augmentation=mirror)
    for i in range(8):
        state = np.full(STATE_SIZE, i + 1, dtype=np.float32)
        buffer.push(state, np.array([0.5, 1.0]), i, state + 1, False)

    states, _, rewards, _, _ = buffer.sample()
    torch.testing.assert_close(states[:, 1], -(rewards + 1))
    buffer.update_priorities(rewards + 2)
    expected = torch.ones(8)
    expected[rewards.long()] = rewards + 2
    torch.testing.assert_close(buffer.priorities, expected)


def test_zero_probability_and_invalid_inputs():
    obs = torch.ones(2, STATE_SIZE)
    actions = torch.ones(2, 2)
    mirror = RandomMirror(p=0, horizon_obs=1, horizon_act=0)
    torch.testing.assert_close(mirror(obs, actions, obs), (obs, actions, obs))
    with pytest.raises(ValueError, match="observation"):
        RandomMirror()(obs, actions, obs)
    with pytest.raises(ValueError, match="actions"):
        mirror(obs, actions[:, :1], obs)
    with pytest.raises(ValueError, match="between"):
        RandomMirror(p=1.1)
