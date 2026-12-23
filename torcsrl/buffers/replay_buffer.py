from typing import Callable, Tuple
import numpy as np
import torch

from torcsrl.buffers.base import BufferBase


ReplayAugmentation = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


class ReplayBuffer(BufferBase):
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
        super().__init__(obs_dim, action_dim, capacity, batch_size, device)
        self.augmentation = augmentation

    def sample(self) -> Tuple[torch.Tensor, ...]:
        assert self.size >= self.batch_size, (
            f"ReplayBuffer of size {self.size} can't sample batch of size {self.batch_size}."
        )
        batch_size = min(self.size, self.batch_size)
        indices = np.random.randint(0, self.size, size=batch_size, dtype=np.int64)
        return self._batch(indices)

    def _batch(self, indices: np.ndarray) -> Tuple[torch.Tensor, ...]:
        """Transform sampled copies only, keeping storage and index order intact."""
        obs_bt = torch.as_tensor(self.obs[indices], dtype=torch.float32, device=self.device)
        actions_bt = torch.as_tensor(self.actions[indices], dtype=torch.float32, device=self.device)
        rewards_bt = torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=self.device)
        obs_next_bt = torch.as_tensor(self.obs_next[indices], dtype=torch.float32, device=self.device)
        dones_bt = torch.as_tensor(self.dones[indices], dtype=torch.float32, device=self.device)

        if self.augmentation is not None:
            obs_bt, actions_bt, obs_next_bt = self.augmentation(obs_bt, actions_bt, obs_next_bt)

        return obs_bt, actions_bt, rewards_bt, obs_next_bt, dones_bt
