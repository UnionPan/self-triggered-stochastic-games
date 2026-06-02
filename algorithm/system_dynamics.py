"""
System Dynamics for Adversarial Buffer Control
===============================================
Implements the scalar system: ẋ(t) = -δx(t) + u₁(t) - u₂(t)

"""

import torch
import numpy as np
from typing import Tuple


class BufferSystem:
    """
    Cyber-Physical Buffer Defense System

    State: x(t) ∈ ℝ - available resource level (buffer state)
    Controls:
        u₁ ∈ [0, 10] - defender's replenishment rate
        u₂ ∈ [0, 8] - adversary's depletion rate
    """

    def __init__(self, delta: float = 0.5, x_ref: float = 5.0):
        """
        Args:
            delta: Natural decay rate (default: 0.5)
            x_ref: Reference state / safety threshold (default: 5.0)
        """
        self.delta = delta
        self.x_ref = x_ref

        # Control bounds
        self.u1_min, self.u1_max = 0.0, 10.0
        self.u2_min, self.u2_max = 0.0, 8.0

        # Dwell time bounds
        self.T1_min, self.T1_max = 0.1, 5.0
        self.T2_min, self.T2_max = 0.1, 10.0  # Increased to allow strategic timing variation

    def dynamics(self, x: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        """
        Continuous dynamics: ẋ = -δx + u₁ - u₂

        Args:
            x: State (buffer level)
            u1: Defender's control (replenishment)
            u2: Adversary's control (depletion)

        Returns:
            State derivative ẋ
        """
        return -self.delta * x + u1 - u2

    def analytical_solution(self, x0: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor,
                           t: torch.Tensor) -> torch.Tensor:
        """
        Analytical solution to ẋ = -δx + u₁ - u₂

        x(t) = e^(-δt) x₀ + (u₁ - u₂)/δ · (1 - e^(-δt))

        Args:
            x0: Initial state
            u1: Defender's control (constant)
            u2: Adversary's control (constant)
            t: Time duration (can be tensor for batched computation)

        Returns:
            State at time t
        """
        exp_term = torch.exp(-self.delta * t)
        equilibrium = (u1 - u2) / self.delta
        return exp_term * x0 + equilibrium * (1 - exp_term)

    def step_rk4(self, x: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor,
                 dt: float) -> torch.Tensor:
        """
        Single RK4 integration step

        Args:
            x: Current state
            u1: Defender's control (constant over dt)
            u2: Adversary's control (constant over dt)
            dt: Time step

        Returns:
            Next state x(t + dt)
        """
        k1 = self.dynamics(x, u1, u2)
        k2 = self.dynamics(x + 0.5 * dt * k1, u1, u2)
        k3 = self.dynamics(x + 0.5 * dt * k2, u1, u2)
        k4 = self.dynamics(x + dt * k3, u1, u2)

        return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def integrate(self, x0: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor,
                  T: float, dt: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Integrate dynamics from x0 for duration T with constant controls

        Args:
            x0: Initial state
            u1: Defender's control (held constant)
            u2: Adversary's control (held constant)
            T: Integration duration
            dt: Integration time step

        Returns:
            trajectory: State trajectory [num_steps, *x_shape]
            times: Time points [num_steps]
        """
        num_steps = int(T / dt) + 1
        trajectory = []
        times = []

        x = x0.clone()
        t = 0.0

        for _ in range(num_steps):
            trajectory.append(x.clone())
            times.append(t)

            if t < T:
                x = self.step_rk4(x, u1, u2, dt)
                t += dt

        trajectory = torch.stack(trajectory)
        times = torch.tensor(times, device=x0.device, dtype=x0.dtype)

        return trajectory, times

    def clip_controls(self, u1: torch.Tensor, u2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Clip controls to feasible bounds"""
        u1_clipped = torch.clamp(u1, self.u1_min, self.u1_max)
        u2_clipped = torch.clamp(u2, self.u2_min, self.u2_max)
        return u1_clipped, u2_clipped

    def clip_dwell_times(self, T1: torch.Tensor, T2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Clip dwell times to feasible bounds"""
        T1_clipped = torch.clamp(T1, self.T1_min, self.T1_max)
        T2_clipped = torch.clamp(T2, self.T2_min, self.T2_max)
        return T1_clipped, T2_clipped


class AugmentedState:
    """
    Augmented state χ = (x, σ₁, θ₁, σ₂, θ₂)

    Components:
        x: Physical state (buffer level)
        σ₁: Defender's residual time until next trigger (clock)
        θ₁: Defender's held control parameter
        σ₂: Adversary's residual time until next trigger (clock)
        θ₂: Adversary's held control parameter
    """

    def __init__(self, x: torch.Tensor, sigma1: torch.Tensor, theta1: torch.Tensor,
                 sigma2: torch.Tensor, theta2: torch.Tensor):
        self.x = x
        self.sigma1 = sigma1
        self.theta1 = theta1
        self.sigma2 = sigma2
        self.theta2 = theta2

    def to_tensor(self) -> torch.Tensor:
        """Convert to flat tensor representation"""
        return torch.cat([
            self.x.view(-1),
            self.sigma1.view(-1),
            self.theta1.view(-1),
            self.sigma2.view(-1),
            self.theta2.view(-1)
        ])

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor):
        """Create from flat tensor representation"""
        x = tensor[0]
        sigma1 = tensor[1]
        theta1 = tensor[2]
        sigma2 = tensor[3]
        theta2 = tensor[4]
        return cls(x, sigma1, theta1, sigma2, theta2)

    def __repr__(self):
        return (f"AugmentedState(x={self.x.item():.3f}, "
                f"σ₁={self.sigma1.item():.3f}, θ₁={self.theta1.item():.3f}, "
                f"σ₂={self.sigma2.item():.3f}, θ₂={self.theta2.item():.3f})")
