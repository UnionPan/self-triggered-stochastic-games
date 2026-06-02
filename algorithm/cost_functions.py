"""
Cost Functionals for Adversarial Buffer Control
================================================
Implements running costs r_i and trigger costs g_i for both players.

Based on equations (12)-(13) from Section 5.
"""

import torch


class CostFunctions:
    """
    Cost functionals for the self-triggered buffer game

    Defender (i=1):
        r₁(x, u₁) = (x - x_ref)² + α₁ u₁²
        g₁(T₁) = K₁ + λ₁ T₁

    Adversary (i=2):
        r₂(x, u₂) = -(x - x_ref)² + α₂ u₂²
        g₂(T₂) = K₂ + λ₂ T₂
    """

    def __init__(self,
                 x_ref: float = 5.0,
                 alpha1: float = 0.1,
                 alpha2: float = 0.1,
                 K1: float = 2.0,
                 lambda1: float = -0.5,
                 K2: float = 1.0,
                 lambda2: float = -0.2,
                 beta1: float = 0.0,
                 beta2: float = 0.0,
                 eta1: float = 0.0,
                 eta2: float = 0.0,
                 gamma: float = 0.1):
        """
        Args:
            x_ref: Reference state (safety threshold)
            alpha1: Defender's control cost weight
            alpha2: Adversary's control cost weight
            K1: Defender's fixed switching cost
            lambda1: Defender's dwell-time reward (negative = incentivize longer)
            K2: Adversary's fixed switching cost
            lambda2: Adversary's dwell-time reward
            beta1: Defender's state-dependent urgency (penalize waiting when far from ref)
            beta2: Adversary's state-dependent urgency
            eta1: Defender's quadratic timing penalty (creates interior optimum)
            eta2: Adversary's quadratic timing penalty (creates interior optimum)
            gamma: Discount rate
        """
        self.x_ref = x_ref
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.K1 = K1
        self.lambda1 = lambda1
        self.K2 = K2
        self.lambda2 = lambda2
        self.beta1 = beta1
        self.beta2 = beta2
        self.eta1 = eta1
        self.eta2 = eta2
        self.gamma = gamma

    def running_cost_defender(self, x: torch.Tensor, u1: torch.Tensor) -> torch.Tensor:
        """
        Defender's running cost: r₁ = (x - x_ref)² + α₁ u₁²

        Penalizes deviation from reference and control effort.

        Args:
            x: State (buffer level)
            u1: Defender's control

        Returns:
            Instantaneous cost
        """
        state_cost = (x - self.x_ref) ** 2
        control_cost = self.alpha1 * u1 ** 2
        return state_cost + control_cost

    def running_cost_adversary(self, x: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        """
        Adversary's running cost: r₂ = -(x - x_ref)² + α₂ u₂²

        Adversary wants to maximize deviation (minimize negative of it).

        Args:
            x: State (buffer level)
            u2: Adversary's control

        Returns:
            Instantaneous cost
        """
        state_cost = -(x - self.x_ref) ** 2
        control_cost = self.alpha2 * u2 ** 2
        return state_cost + control_cost

    def trigger_cost_defender(self, T1: torch.Tensor, x: torch.Tensor = None) -> torch.Tensor:
        """
        Defender's trigger cost: g₁ = K₁ + λ₁·T₁ + η₁·T₁² + β₁·|x - x_ref|

        Fixed setup cost K₁ penalizes frequent switching.
        λ₁ < 0 rewards longer dwell times (communication savings).
        η₁ > 0 creates quadratic penalty (interior optimum with λ₁ < 0).
        β₁ > 0 creates urgency when state deviates from reference.

        Args:
            T1: Defender's dwell time
            x: Current state (for state-dependent urgency)

        Returns:
            Trigger cost
        """
        base_cost = self.K1 + self.lambda1 * T1

        # Add quadratic penalty
        if self.eta1 != 0.0:
            base_cost = base_cost + self.eta1 * T1 ** 2

        # Add state-dependent urgency
        if x is not None and self.beta1 != 0.0:
            urgency = self.beta1 * torch.abs(x - self.x_ref)
            return base_cost + urgency

        return base_cost

    def trigger_cost_adversary(self, T2: torch.Tensor, x: torch.Tensor = None) -> torch.Tensor:
        """
        Adversary's trigger cost: g₂ = K₂ + λ₂·T₂ + η₂·T₂² + β₂·|x - x_ref|

        λ₂ < 0 rewards longer dwell times.
        η₂ > 0 creates quadratic penalty (interior optimum with λ₂ < 0).
        β₂ > 0 creates urgency when state deviates from reference.
        For adversary, |x - x_ref| large is good (running cost is negative),
        but waiting when far from ref still costs via urgency.

        Args:
            T2: Adversary's dwell time
            x: Current state (for state-dependent urgency)

        Returns:
            Trigger cost
        """
        base_cost = self.K2 + self.lambda2 * T2

        # Add quadratic penalty
        if self.eta2 != 0.0:
            base_cost = base_cost + self.eta2 * T2 ** 2

        # Add state-dependent urgency
        if x is not None and self.beta2 != 0.0:
            urgency = self.beta2 * torch.abs(x - self.x_ref)
            return base_cost + urgency

        return base_cost

    def integrate_running_cost(self, x_traj: torch.Tensor, u1: torch.Tensor,
                                u2: torch.Tensor, times: torch.Tensor,
                                player: int) -> torch.Tensor:
        """
        Integrate running cost along a trajectory with discounting

        ∫₀ᵀ e^(-γt) r_i(x(t), u_i) dt

        Args:
            x_traj: State trajectory [num_steps]
            u1: Defender's control (constant)
            u2: Adversary's control (constant)
            times: Time points [num_steps]
            player: 1 for defender, 2 for adversary

        Returns:
            Integrated discounted cost
        """
        if player == 1:
            running_costs = self.running_cost_defender(x_traj, u1)
        elif player == 2:
            running_costs = self.running_cost_adversary(x_traj, u2)
        else:
            raise ValueError(f"Invalid player: {player}")

        # Discount factors
        discount = torch.exp(-self.gamma * times)

        # Trapezoidal integration
        dt = times[1:] - times[:-1]
        integrand = 0.5 * (running_costs[:-1] * discount[:-1] +
                           running_costs[1:] * discount[1:])
        total_cost = torch.sum(integrand * dt)

        return total_cost

    def total_cost(self, x_trajectory: torch.Tensor, u1_sequence: list,
                   u2_sequence: list, trigger_times: list, dwell_times: list,
                   player: int) -> torch.Tensor:
        """
        Compute total discounted cost over a full simulation

        J = ∫₀^∞ e^(-γt) r_i(x(t), u_i(t)) dt + Σ_k e^(-γτ_k) g_i(T_k)

        Args:
            x_trajectory: Full state trajectory
            u1_sequence: List of defender's controls per interval
            u2_sequence: List of adversary's controls per interval
            trigger_times: List of trigger instants
            dwell_times: List of dwell times
            player: 1 for defender, 2 for adversary

        Returns:
            Total discounted cost
        """
        # This is a simplified version - full implementation would need
        # to track intervals between triggers properly
        raise NotImplementedError("Use cost_from_simulation instead")
