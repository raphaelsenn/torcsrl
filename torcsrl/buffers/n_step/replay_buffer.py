from typing import Tuple
import numpy as np
import torch

from torcsrl.buffers.replay_buffer import ReplayAugmentation, ReplayBuffer


class NStepReplayBuffer(ReplayBuffer):
    def __init__(
            self, 
            obs_dim: int, 
            action_dim: int, 
            capacity: int, 
            batch_size: int,
            device: str = "cpu",
            *,
            augmentation: ReplayAugmentation | None = None,
    ) -> None:
        super().__init__(obs_dim, action_dim, capacity, batch_size, device, augmentation=augmentation)
        self.steps = np.empty_like(self.dones)   # Only relevant if t + n > T

    def push(
            self,
            obs: np.ndarray,
            action: np.ndarray,
            reward: float, 
            obs_next: np.ndarray, 
            dones: bool,
            steps: float,
    ) -> None:
        pos = self.position

        self.obs[pos] = obs.astype(np.float32)
        self.actions[pos] = action.astype(np.float32)
        self.rewards[pos] = float(reward)
        self.obs_next[pos] = obs_next.astype(np.float32)
        self.dones[pos] = float(dones)
        self.steps[pos] = float(steps)
        
        self.position = (pos + 1) % self.capacity 
        self.size = min(self.size + 1, self.capacity)

    def _batch(self, indices: np.ndarray) -> Tuple[torch.Tensor, ...]:
        batch = super()._batch(indices)
        steps_bt = torch.as_tensor(self.steps[indices], dtype=torch.float32, device=self.device)
        return (*batch, steps_bt)
