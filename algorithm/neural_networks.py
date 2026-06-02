"""
Neural Network Architecture for Scalar Stackelberg Game
================================================================

Key insights:
1. Leader observes: [x, σ₂, θ₂] (3D) - opponent's state
2. Follower observes: [x, σ₁, θ₁] (3D) + leader's policy params
3. Value function: full state [x, σ₁, θ₁, σ₂, θ₂] (5D) + leader params

For scalar problem: MINIMAL networks!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeaderPolicy(nn.Module):
    """
    Leader policy: π₁(x, σ₂, θ₂) → (T₁, θ₁)

    Input: 3D (only observes opponent's state + physical state)
    Output: 2D (dwell time + control)

    Tiny network: 3 → hidden → 2
    """

    def __init__(self, hidden_dim: int = 8,
                 T_min: float = 0.1, T_max: float = 5.0,
                 theta_min: float = 0.0, theta_max: float = 10.0):
        super().__init__()
        self.T_min, self.T_max = T_min, T_max
        self.theta_min, self.theta_max = theta_min, theta_max

        # Minimal network
        self.fc1 = nn.Linear(3, hidden_dim)  # 3D input: [x, σ₂, θ₂]
        self.fc2 = nn.Linear(hidden_dim, 2)   # 2D output: [T₁, θ₁]

    def forward(self, x: torch.Tensor, sigma2: torch.Tensor,
                theta2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Physical state [batch]
            sigma2: Adversary's clock [batch]
            theta2: Adversary's control [batch]

        Returns:
            T1: Leader's dwell time [batch]
            theta1: Leader's control [batch]
        """
        # Stack observations
        obs = torch.stack([x, sigma2, theta2], dim=-1)  # [batch, 3]

        # Forward pass
        h = torch.tanh(self.fc1(obs))
        out = self.fc2(h)

        # Bounded outputs
        T1 = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(out[:, 0])
        theta1 = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(out[:, 1])

        return T1, theta1

    def forward_augmented(self, chi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience method for augmented state input.

        Args:
            chi: Augmented state [batch, 5] = (x, σ₁, θ₁, σ₂, θ₂)

        Returns:
            T1, theta1
        """
        x = chi[:, 0]
        sigma2 = chi[:, 3]
        theta2 = chi[:, 4]
        return self.forward(x, sigma2, theta2)


class FollowerNetworks(nn.Module):
    """
    Follower networks conditioned on leader's policy.

    Policy: π₂(x, σ₁, θ₁; ξ) → (T₂, θ₂)
    Value:  V₂(x, σ₁, θ₁, σ₂, θ₂; ξ) → scalar

    Key: Explicitly conditioned on leader's policy parameters ξ
    """

    def __init__(self, leader_param_dim: int, hidden_dim: int = 16,
                 T_min: float = 0.1, T_max: float = 5.0,
                 theta_min: float = 0.0, theta_max: float = 8.0,
                 embed_dim: int = 3,
                 trainable_embedding: bool = True):
        super().__init__()
        self.T_min, self.T_max = T_min, T_max
        self.theta_min, self.theta_max = theta_min, theta_max

        # Embed leader parameters to keep input dimension small/stable
        self.param_encoder = nn.Linear(leader_param_dim, embed_dim)
        if not trainable_embedding:
            for p in self.param_encoder.parameters():
                p.requires_grad = False

        # Policy network: π₂(x, σ₁, θ₁; ξ)
        # Input: 3D observations + embedded leader params
        self.policy_net = nn.Sequential(
            nn.Linear(3 + embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)  # (T₂, θ₂)
        )

        # Value network: V₂(x, σ₁, θ₁, σ₂, θ₂; ξ)
        # Input: 5D full state + embedded leader params
        self.value_net = nn.Sequential(
            nn.Linear(5 + embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def policy_forward(self, x: torch.Tensor, sigma1: torch.Tensor,
                      theta1: torch.Tensor, leader_params: torch.Tensor) -> tuple:
        """
        Follower's policy conditioned on leader.

        Args:
            x: Physical state [batch]
            sigma1: Leader's clock [batch]
            theta1: Leader's control [batch]
            leader_params: Flattened leader policy parameters [batch, param_dim]

        Returns:
            T2, theta2
        """
        # Stack follower's observations
        obs = torch.stack([x, sigma1, theta1], dim=-1)  # [batch, 3]

        # Concatenate with embedded leader params
        leader_embed = torch.tanh(self.param_encoder(leader_params))
        conditioned_input = torch.cat([obs, leader_embed], dim=-1)

        # Forward pass
        out = self.policy_net(conditioned_input)

        # Bounded outputs
        T2 = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(out[:, 0])
        theta2 = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(out[:, 1])

        return T2, theta2

    def value_forward(self, chi: torch.Tensor, leader_params: torch.Tensor) -> torch.Tensor:
        """
        Follower's value function conditioned on leader.

        Args:
            chi: Full augmented state [batch, 5] = (x, σ₁, θ₁, σ₂, θ₂)
            leader_params: Flattened leader policy parameters [batch, param_dim]

        Returns:
            V2: Value [batch]
        """
        leader_embed = torch.tanh(self.param_encoder(leader_params))
        # Concatenate full state with embedded leader params
        conditioned_input = torch.cat([chi, leader_embed], dim=-1)

        # Forward pass
        value = self.value_net(conditioned_input)
        return value.squeeze(-1)


class StackelbergNetworks:
    """
    Minimal architecture for scalar Stackelberg game.

    Leader: 3D → hidden → 2  (~50-100 params depending on hidden_dim)
    Follower policy: (3 + leader_params) → hidden → 2
    Follower value: (5 + leader_params) → hidden → 1

    Total: ~700-3500 params (depending on hidden_dim)
    """

    def __init__(self, leader_hidden: int = 8, follower_hidden: int = 16,
                 T1_bounds: tuple = (0.1, 5.0), T2_bounds: tuple = (0.1, 5.0),
                 theta1_bounds: tuple = (0.0, 10.0), theta2_bounds: tuple = (0.0, 8.0),
                 embed_dim: int = 3,
                 trainable_embedding: bool = True):

        # Leader policy
        self.leader_policy = LeaderPolicy(
            hidden_dim=leader_hidden,
            T_min=T1_bounds[0], T_max=T1_bounds[1],
            theta_min=theta1_bounds[0], theta_max=theta1_bounds[1]
        )

        # Count leader params
        leader_param_dim = sum(p.numel() for p in self.leader_policy.parameters())

        # Follower networks (conditioned on leader)
        self.follower = FollowerNetworks(
            leader_param_dim=leader_param_dim,
            hidden_dim=follower_hidden,
            T_min=T2_bounds[0], T_max=T2_bounds[1],
            theta_min=theta2_bounds[0], theta_max=theta2_bounds[1],
            embed_dim=embed_dim,
            trainable_embedding=trainable_embedding
        )

    def _get_leader_params(self, batch_size: int) -> torch.Tensor:
        """
        Get flattened leader parameters, repeated for batch.

        Returns: [batch_size, param_dim]
        """
        params = []
        for p in self.leader_policy.parameters():
            params.append(p.flatten())

        leader_params_flat = torch.cat(params)  # [param_dim]
        return leader_params_flat.unsqueeze(0).expand(batch_size, -1)  # [batch, param_dim]

    def follower_policy(self, chi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Follower's policy: π₂(x, σ₁, θ₁; ξ)

        Args:
            chi: Augmented state [batch, 5]

        Returns:
            T2, theta2
        """
        batch_size = chi.shape[0]

        # Extract follower's observations
        x = chi[:, 0]
        sigma1 = chi[:, 1]
        theta1 = chi[:, 2]

        # Get leader params (detached for policy evaluation)
        with torch.no_grad():
            leader_params = self._get_leader_params(batch_size)

        return self.follower.policy_forward(x, sigma1, theta1, leader_params)

    def follower_value(self, chi: torch.Tensor) -> torch.Tensor:
        """
        Follower's value: V₂(χ; ξ)

        Args:
            chi: Augmented state [batch, 5]

        Returns:
            V2: Value [batch]
        """
        batch_size = chi.shape[0]

        # Get leader params (detached for value evaluation)
        with torch.no_grad():
            leader_params = self._get_leader_params(batch_size)

        return self.follower.value_forward(chi, leader_params)

    def follower_value_with_net(self, chi: torch.Tensor, value_net: torch.nn.Module) -> torch.Tensor:
        """
        Evaluate a provided value network with detached leader params.
        Useful for target networks.
        """
        batch_size = chi.shape[0]
        with torch.no_grad():
            leader_params = self._get_leader_params(batch_size)
        conditioned_input = torch.cat([chi, leader_params], dim=-1)
        return value_net(conditioned_input).squeeze(-1)

    def all_parameters(self):
        """All parameters"""
        params = list(self.leader_policy.parameters())
        params += list(self.follower.parameters())
        return params
