import numpy as np
import pytest
import torch

from torcsrl.buffers.replay_buffer import ReplayBuffer


@pytest.fixture
def buffer(env):
    return ReplayBuffer(
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        capacity=4,
        batch_size=2,
    )


@pytest.fixture
def transitions(env, buffer):
    """Drive one step past the buffer's capacity."""
    obs, info = env.reset()
    steps = []
    for _ in range(buffer.capacity + 1):
        action = info["expert_action"]
        next_obs, reward, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated
        steps.append((obs, action, reward, next_obs, terminated))
        obs = next_obs
    return steps


class TestReplayBuffer:
    def test_push_overwrites_the_oldest_transition(self, buffer, transitions):
        assert len(buffer) == buffer.position == 0
        for step, transition in enumerate(transitions, start=1):
            buffer.push(*transition)
            assert len(buffer) == min(step, buffer.capacity)
            assert buffer.position == step % buffer.capacity

        obs, action, reward, next_obs, _ = transitions[-1]
        np.testing.assert_array_equal(buffer.obs[0], obs)
        np.testing.assert_array_equal(buffer.obs_next[0], next_obs)
        np.testing.assert_array_equal(buffer.actions[0], action)
        assert buffer.rewards[0] == pytest.approx(reward)

    def test_sample_returns_a_batch_of_transitions(self, buffer, transitions):
        for transition in transitions:
            buffer.push(*transition)

        batch = buffer.sample()
        for tensor in batch:
            assert tensor.dtype == torch.float32
            assert tensor.device.type == "cpu"

        obs, actions, rewards, next_obs, dones = batch
        assert obs.shape == next_obs.shape == (buffer.batch_size, buffer.obs_dim)
        assert actions.shape == (buffer.batch_size, buffer.action_dim)
        assert rewards.shape == dones.shape == (buffer.batch_size,)
        assert not dones.any()
