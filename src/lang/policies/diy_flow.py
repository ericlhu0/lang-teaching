"""Barebones Flow Policy."""

from typing import TypeAlias

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lang.policies.base_policy import Policy

O: TypeAlias = torch.Tensor
A: TypeAlias = torch.Tensor


class DIYFlowPolicy(nn.Module, Policy[O, A]):
    """Barebones Flow Policy."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        flow_steps: int,
        mlp_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.timestep_dim = 1

        self.mlp_in_dim = self.obs_dim + self.act_dim + self.timestep_dim
        self.mlp_out_dim = self.act_dim
        self.mlp_hidden_dim = mlp_hidden_dim

        self.flow_steps = flow_steps

        self.network = nn.Sequential(
            nn.Linear(self.mlp_in_dim, self.mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden_dim, self.mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden_dim, self.mlp_out_dim),
        )

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=3e-4)
        self.loss_fn = nn.MSELoss()

    def get_vel(self, action: A, obs: O, t: torch.Tensor) -> torch.Tensor:
        """Predict the flow velocity at `action` and time `t` in [0, 1], given obs."""
        feature = torch.cat([action, obs, t], dim=-1)
        return self.network(feature)

    @torch.no_grad()
    def get_action(self, obs: O) -> A:
        """Sample an action by integrating predicted velcities from noise."""
        action = torch.randn(self.act_dim)
        for i in range(self.flow_steps):
            t = torch.tensor([i / self.flow_steps])
            action = action + self.get_vel(action, obs, t) / self.flow_steps

        return action

    def forward(self, obs: O) -> A:
        """Sample an action."""
        return self.get_action(obs)

    def train_flow(
        self, dataset: Dataset[tuple[O, A]], epochs: int
    ) -> dict[int, float]:
        """Train with flow-matching loss."""
        loader = DataLoader(dataset, batch_size=None, shuffle=True)
        train_log: dict[int, float] = {}

        for i in range(epochs):
            running_loss = 0.0
            for obs, label in loader:
                self.optimizer.zero_grad()

                t = torch.rand(1)
                action_noise = torch.randn_like(label)
                action = action_noise * (1 - t) + label * t

                pred = self.get_vel(action, obs, t)

                # !!!! target is (label - action_noise) because we predict transform
                # from noise to action, not the action
                loss = self.loss_fn(pred, label - action_noise)

                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()

            train_log[i] = running_loss

        return train_log
