"""Left-right reflection of TORCS transitions sampled for training."""

import torch

from gym_torcs.observation import STATE_SIZE


class RandomMirror:
    """Reflect each transition with probability p, including its whole HistoryWrapper stack.

    For unstacked observations, use horizon_obs=1 and horizon_act=0.
    """

    def __init__(self, p: float = 0.5, *, horizon_obs: int = 3, horizon_act: int = 3) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be between 0 and 1.")
        if horizon_obs < 1 or horizon_act < 0:
            raise ValueError("horizon_obs must be positive and horizon_act nonnegative.")

        self.p = p
        self.name = f"mirror{p:g}"
        state_end = horizon_obs * STATE_SIZE
        self.obs_dim = state_end + 2 * horizon_act

        # HistoryWrapper flattens all states first, then [steer, throttle] pairs.
        self.columns = torch.arange(self.obs_dim)
        states = self.columns[:state_end].view(horizon_obs, STATE_SIZE)
        states[:, 7:26] = states[:, 7:26].flip(1)  # Reverse the track sensor angles.

        self.signs = torch.ones(self.obs_dim)
        signs = self.signs[:state_end].view(horizon_obs, STATE_SIZE)
        signs[:, [1, 3, 5, 6]] = -1  # Lateral speed and acceleration, angle, track position
        signs[:, 26:] = -1  # Line offset, signed curvature and sideslip
        self.signs[state_end::2] = -1  # Past steering commands

    def __call__(
        self, obs: torch.Tensor, actions: torch.Tensor, obs_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim or obs_next.shape != obs.shape:
            raise ValueError(f"Expected both observation batches to have shape (batch, {self.obs_dim}).")
        if actions.shape != (len(obs), 2):
            raise ValueError("Expected actions of shape (batch, 2) for steering and throttle.")
        if self.p == 0:
            return obs, actions, obs_next

        # Keep the mapping on the sampling device and share one decision across the transition.
        self.columns = self.columns.to(obs.device)
        self.signs = self.signs.to(obs)
        mask = torch.rand((len(obs), 1), device=obs.device) < self.p

        def reflect(x: torch.Tensor) -> torch.Tensor:
            return torch.where(mask, x.index_select(1, self.columns) * self.signs, x)

        steer = torch.where(mask, -actions[:, :1], actions[:, :1])
        return reflect(obs), torch.cat((steer, actions[:, 1:]), dim=1), reflect(obs_next)
