from typing import Tuple
import numpy as np
import torch

from torcsrl.buffers.base import BufferBase


"""
NOTE: This code is taken from:
    For SALE: State-Action Representation Learning for Deep Reinforcement Learning, Fujimoto et al., 2023
    https://arxiv.org/abs/2306.02451
    https://github.com/sfujim/TD7
"""


class LapReplayBuffer(BufferBase):
    """
    Loss-Adjusted Prioritized Experience Replay.
    
    Read more here: https://arxiv.org/pdf/2007.06049 
    """
    def __init__(
            self, 
            obs_dim: int, 
            action_dim: int, 
            capacity: int, 
            batch_size: int,
            device: str = "cpu"
    ) -> None:
        super().__init__(obs_dim, action_dim, capacity, batch_size, device)
        # Kept on the device: sampling takes a cumsum over all priorities every gradient step,
        # and copying a numpy array of up to `capacity` floats to the device each time is slow.
        self.priorities = torch.zeros(capacity, dtype=torch.float32, device=self.device)
        self.max_priority = 1.0

    def push(
            self,
            obs: np.ndarray,
            action: np.ndarray,
            reward: float, 
            obs_next: np.ndarray, 
            dones: bool,
    ) -> None:
        pos = self.position

        self.obs[pos] = obs.astype(np.float32)
        self.actions[pos] = action.astype(np.float32)
        self.rewards[pos] = float(reward)
        self.obs_next[pos] = obs_next.astype(np.float32)
        self.dones[pos] = float(dones)
        self.priorities[pos] = self.max_priority

        self.position = (pos + 1) % self.capacity 
        self.size = min(self.size + 1, self.capacity)

    @torch.no_grad()
    def sample(self) -> Tuple[torch.Tensor, ...]:
        assert self.size >= self.batch_size, (
            f"ReplayBuffer of size {self.size} can't sample batch of size {self.batch_size}."
        )
        batch_size = min(self.size, self.batch_size)

        csum = torch.cumsum(self.priorities[:self.size], 0)
        val = torch.rand(size=(batch_size,), device=self.device) * csum[-1]
        # Float rounding in the cumsum can push searchsorted one past the end
        self.indices_t = torch.searchsorted(csum, val).clamp_(max=self.size - 1)
        self.indices = self.indices_t.cpu().numpy()
        
        obs_bt = torch.as_tensor(self.obs[self.indices], dtype=torch.float32, device=self.device)
        actions_bt = torch.as_tensor(self.actions[self.indices], dtype=torch.float32, device=self.device)
        rewards_bt = torch.as_tensor(self.rewards[self.indices], dtype=torch.float32, device=self.device)
        obs_next_bt = torch.as_tensor(self.obs_next[self.indices], dtype=torch.float32, device=self.device)
        dones_bt = torch.as_tensor(self.dones[self.indices], dtype=torch.float32, device=self.device)

        return obs_bt, actions_bt, rewards_bt, obs_next_bt, dones_bt
    
    def update_priorities(self, priorities: torch.Tensor | np.ndarray) -> None:
        priorities = torch.as_tensor(priorities, dtype=torch.float32, device=self.device).detach().view(-1)

        self.priorities[self.indices_t] = priorities
        # Only the batch's priorities changed, so the running max only needs those (as in the TD7 reference).
        self.max_priority = max(float(priorities.max()), self.max_priority)

    def reset_max_priority(self) -> None:
        self.max_priority = float(self.priorities[:self.size].max())
