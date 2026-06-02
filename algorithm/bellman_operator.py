"""
Bellman Operators for Stackelberg Self-Triggered Game
======================================================
Implements the follower's Bellman operator and value iteration.

Based on Sections 4.2 and Theorem 2 (Stackelberg formulation).
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Callable

from system_dynamics import BufferSystem, AugmentedState
from cost_functions import CostFunctions


class BellmanOperator:
    """
    Bellman operator for the follower (Adversary) given leader's policy

    𝔖_{π₁}[V](χ) = {
        𝒫_τ[V](χ)                        if χ ∈ Ω_flow,
        inf_{T₂,θ₂} {g₂(T₂) + V(χ⁺)}    if χ ∈ Γ₂ (follower acts),
        V(Update via π₁(χ))               if χ ∈ Γ₁ (leader acts)
    }

    where τ(χ) = min{σ₁, σ₂} is the time to next boundary.
    """

    def __init__(self,
                 system: BufferSystem,
                 costs: CostFunctions,
                 dt: float = 0.01):
        """
        Args:
            system: System dynamics
            costs: Cost functionals
            dt: Integration time step
        """
        self.system = system
        self.costs = costs
        self.dt = dt
        self.gamma = costs.gamma

    def flow_operator(self,
                      value_fn: Callable,
                      chi: torch.Tensor,
                      tau: torch.Tensor) -> torch.Tensor:
        """
        Flow operator 𝒫_τ[V]: Integrate running cost until boundary hit

        𝒫_τ[V](χ) = ∫₀^τ e^(-γt) r₂(x(t), θ₁, θ₂) dt + e^(-γτ) V(χ(τ))

        Args:
            value_fn: Value function V(χ)
            chi: Current augmented state [batch, 5] = (x, σ₁, θ₁, σ₂, θ₂)
            tau: Time to next boundary [batch]

        Returns:
            Integrated value [batch]
        """
        # Clamp τ away from zero to enforce contraction numerically
        min_tau = min(self.system.T1_min, self.system.T2_min)
        tau_eff = torch.clamp(tau, min=min_tau)

        x0 = chi[:, 0]
        sigma1 = chi[:, 1]
        sigma2 = chi[:, 3]
        theta1 = chi[:, 2]
        theta2 = chi[:, 4]

        delta = self.system.delta
        gamma = self.gamma
        alpha2 = self.costs.alpha2
        x_ref = self.system.x_ref

        exp_d = torch.exp(-delta * tau_eff)
        B = (theta1 - theta2) / delta
        A = x0 - B
        B_minus_ref = B - x_ref

        k1 = gamma + 2 * delta
        k2 = gamma + delta

        # Closed-form integral of running cost r2 = -(x-x_ref)^2 + α2 u2^2
        term1 = -A.pow(2) * (1 - torch.exp(-k1 * tau_eff)) / k1
        term2 = -2 * A * B_minus_ref * (1 - torch.exp(-k2 * tau_eff)) / k2
        term3 = -B_minus_ref.pow(2) * (1 - torch.exp(-gamma * tau_eff)) / gamma
        term4 = alpha2 * theta2.pow(2) * (1 - torch.exp(-gamma * tau_eff)) / gamma
        running_cost = term1 + term2 + term3 + term4

        # Terminal state at boundary
        x_tau = exp_d * x0 + B * (1 - exp_d)
        chi_terminal = chi.clone()
        chi_terminal[:, 0] = x_tau
        chi_terminal[:, 1] = torch.clamp(sigma1 - tau_eff, min=0.0)  # σ₁(τ)
        chi_terminal[:, 3] = torch.clamp(sigma2 - tau_eff, min=0.0)  # σ₂(τ)

        # Terminal value
        terminal_value = value_fn(chi_terminal) * torch.exp(-self.gamma * tau_eff)

        return running_cost + terminal_value

    def intervention_operator_follower_gradient(self,
                                                value_fn: Callable,
                                                chi: torch.Tensor,
                                                follower_policy: Callable = None,
                                                num_iterations: int = 10,
                                                lr: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Gradient-based optimization for follower's intervention operator

        Much faster than grid search! Uses analytical gradients through the neural network.

        Args:
            value_fn: Value function V(χ)
            chi: State at boundary [batch, 5] with σ₂ = 0
            follower_policy: Initial guess from neural network
            num_iterations: Number of gradient steps
            lr: Learning rate

        Returns:
            optimal_value, optimal_T2, optimal_theta2
        """
        batch_size = chi.shape[0]
        device = chi.device

        # Initialize with neural network prediction (good starting point)
        if follower_policy is not None:
            with torch.no_grad():
                T2_init, theta2_init = follower_policy(chi)
        else:
            # Random initialization if no policy available
            T2_init = torch.rand(batch_size, device=device) * (self.system.T2_max - self.system.T2_min) + self.system.T2_min
            theta2_init = torch.rand(batch_size, device=device) * (self.system.u2_max - self.system.u2_min) + self.system.u2_min

        # Optimize with gradient descent
        T2 = T2_init.clone().detach().requires_grad_(True)
        theta2 = theta2_init.clone().detach().requires_grad_(True)

        optimizer = torch.optim.Adam([T2, theta2], lr=lr)

        for _ in range(num_iterations):
            optimizer.zero_grad()

            # Clamp to bounds (soft constraints via tanh)
            T2_clamped = self.system.T2_min + (self.system.T2_max - self.system.T2_min) * torch.sigmoid(T2)
            theta2_clamped = self.system.u2_min + (self.system.u2_max - self.system.u2_min) * torch.sigmoid(theta2)

            # Compute objective
            chi_reset = chi.clone()
            chi_reset[:, 3] = T2_clamped
            chi_reset[:, 4] = theta2_clamped

            trigger_cost = self.costs.trigger_cost_adversary(T2_clamped, x=chi[:, 0])
            value = value_fn(chi_reset)
            objective = trigger_cost + value

            loss = objective.mean()
            loss.backward()
            optimizer.step()

        # Final clamped values
        with torch.no_grad():
            T2_optimal = self.system.T2_min + (self.system.T2_max - self.system.T2_min) * torch.sigmoid(T2)
            theta2_optimal = self.system.u2_min + (self.system.u2_max - self.system.u2_min) * torch.sigmoid(theta2)

            chi_final = chi.clone()
            chi_final[:, 3] = T2_optimal
            chi_final[:, 4] = theta2_optimal

            trigger_cost_final = self.costs.trigger_cost_adversary(T2_optimal, x=chi[:, 0])
            value_final = value_fn(chi_final)
            optimal_value = trigger_cost_final + value_final

        return optimal_value, T2_optimal, theta2_optimal

    def intervention_operator_follower(self,
                                        value_fn: Callable,
                                        chi: torch.Tensor,
                                        num_samples: int = 20,
                                        follower_policy: Callable = None,
                                        use_policy: bool = False,
                                        use_gradient: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Intervention operator for follower (when σ₂ = 0)

        𝒫₂[V](χ) = inf_{T₂, θ₂} { g₂(T₂) + V(x, σ₁, θ₁, T₂, θ₂) }

        Args:
            value_fn: Value function V(χ)
            chi: State at boundary [batch, 5] with σ₂ = 0
            num_samples: Number of samples per dimension (for grid search)
            follower_policy: Neural network policy (if use_policy=True or use_gradient=True)
            use_policy: If True, use neural network directly (fastest, ~225x faster)
            use_gradient: If True, use gradient-based optimization (fast, ~20x faster)

        Returns:
            optimal_value: Minimum value [batch]
            optimal_T2: Optimal dwell time [batch]
            optimal_theta2: Optimal control [batch]
        """
        batch_size = chi.shape[0]
        device = chi.device

        # Method 1: Use trained neural network policy directly (fastest)
        if use_policy and follower_policy is not None:
            T2_optimal, theta2_optimal = follower_policy(chi)

            # Compute value
            chi_reset = chi.clone()
            chi_reset[:, 3] = T2_optimal  # σ₂ ← T₂
            chi_reset[:, 4] = theta2_optimal  # θ₂ ← new control

            trigger_costs = self.costs.trigger_cost_adversary(T2_optimal, x=chi[:, 0])
            values = value_fn(chi_reset)
            optimal_value = trigger_costs + values

            return optimal_value, T2_optimal, theta2_optimal

        # Method 2: Gradient-based optimization (faster than grid search)
        if use_gradient:
            return self.intervention_operator_follower_gradient(
                value_fn, chi, follower_policy, num_iterations=10, lr=0.1
            )

        # Method 3 (slowest): Grid search (used only for initial warmup)
        # Create grid of (T₂, θ₂) choices
        T2_grid = torch.linspace(
            self.system.T2_min, self.system.T2_max, num_samples, device=device
        )
        theta2_grid = torch.linspace(
            self.system.u2_min, self.system.u2_max, num_samples, device=device
        )

        # Meshgrid
        T2_mesh, theta2_mesh = torch.meshgrid(T2_grid, theta2_grid, indexing='ij')
        T2_flat = T2_mesh.flatten()
        theta2_flat = theta2_mesh.flatten()
        num_choices = len(T2_flat)

        # Expand chi to evaluate all choices
        chi_expanded = chi.unsqueeze(1).expand(-1, num_choices, -1)  # [batch, choices, 5]
        chi_flat = chi_expanded.reshape(-1, 5)

        # Update with new choices (reset σ₂ to T₂, θ₂ to new value)
        T2_expanded = T2_flat.unsqueeze(0).expand(batch_size, -1).reshape(-1)
        theta2_expanded = theta2_flat.unsqueeze(0).expand(batch_size, -1).reshape(-1)

        chi_reset = chi_flat.clone()
        chi_reset[:, 3] = T2_expanded  # σ₂ ← T₂
        chi_reset[:, 4] = theta2_expanded  # θ₂ ← new control

        # Compute trigger cost + value (state x is needed for urgency)
        trigger_costs = self.costs.trigger_cost_adversary(T2_expanded, x=chi_flat[:, 0])
        values = value_fn(chi_reset)
        total_costs = trigger_costs + values

        # Reshape and find minimum
        total_costs = total_costs.reshape(batch_size, num_choices)
        optimal_idx = torch.argmin(total_costs, dim=1)

        optimal_value = total_costs[torch.arange(batch_size), optimal_idx]
        optimal_T2 = T2_flat[optimal_idx]
        optimal_theta2 = theta2_flat[optimal_idx]

        return optimal_value, optimal_T2, optimal_theta2

    def intervention_operator_leader(self,
                                      value_fn: Callable,
                                      chi: torch.Tensor,
                                      leader_policy: Callable) -> torch.Tensor:
        """
        Update when leader acts (σ₁ = 0)

        Follower's value transitions: V(χ⁻) → V(χ⁺) where χ⁺ uses leader's new (T₁, θ₁)

        Args:
            value_fn: Value function V(χ)
            chi: State at boundary [batch, 5] with σ₁ = 0
            leader_policy: π₁(χ) → (T₁, θ₁)

        Returns:
            Updated value [batch]
        """
        # Leader chooses new (T₁, θ₁)
        T1_new, theta1_new = leader_policy(chi)

        # Update augmented state
        chi_reset = chi.clone()
        chi_reset[:, 1] = T1_new  # σ₁ ← T₁
        chi_reset[:, 2] = theta1_new  # θ₁ ← new control

        # No immediate cost for follower when leader acts
        return value_fn(chi_reset)

    def apply_operator(self,
                       value_fn: Callable,
                       chi: torch.Tensor,
                       leader_policy: Callable,
                       num_samples: int = 20,
                       follower_policy: Callable = None,
                       use_policy: bool = False,
                       use_gradient: bool = False) -> torch.Tensor:
        """
        Full Bellman operator application

        Args:
            value_fn: Current value function approximation
            chi: Batch of augmented states [batch, 5]
            leader_policy: Leader's policy π₁(χ)
            num_samples: Grid resolution for intervention operator
            follower_policy: Follower's policy (for fast evaluation)
            use_policy: Use neural policy instead of grid search (fastest)
            use_gradient: Use gradient-based optimization (faster than grid search)

        Returns:
            Updated values [batch]
        """
        batch_size = chi.shape[0]
        device = chi.device

        sigma1 = chi[:, 1]
        sigma2 = chi[:, 3]

        # Determine which region each state is in
        tau = torch.minimum(sigma1, sigma2)  # Time to next boundary

        in_flow = (sigma1 > 1e-6) & (sigma2 > 1e-6)
        on_gamma1 = (sigma1 <= 1e-6) & (sigma2 > 1e-6)  # Leader acts
        on_gamma2 = (sigma2 <= 1e-6) & (sigma1 > 1e-6)  # Follower acts
        on_both = (sigma1 <= 1e-6) & (sigma2 <= 1e-6)  # Simultaneous

        updated_values = torch.zeros(batch_size, device=device)

        # Flow region
        if in_flow.any():
            chi_flow = chi[in_flow]
            tau_flow = tau[in_flow]
            updated_values[in_flow] = self.flow_operator(value_fn, chi_flow, tau_flow)

        # Leader acts (Γ₁)
        if on_gamma1.any():
            chi_gamma1 = chi[on_gamma1]
            updated_values[on_gamma1] = self.intervention_operator_leader(
                value_fn, chi_gamma1, leader_policy
            )

        # Follower acts (Γ₂)
        if on_gamma2.any():
            chi_gamma2 = chi[on_gamma2]
            opt_val, _, _ = self.intervention_operator_follower(
                value_fn, chi_gamma2, num_samples, follower_policy, use_policy, use_gradient
            )
            updated_values[on_gamma2] = opt_val

        # Both act (handle as sequential: leader first, then follower)
        if on_both.any():
            chi_both = chi[on_both]
            # Leader acts first
            chi_after_leader = chi_both.clone()
            T1, theta1 = leader_policy(chi_both)
            chi_after_leader[:, 1] = T1
            chi_after_leader[:, 2] = theta1
            chi_after_leader[:, 3] = 0.0  # Still at boundary for follower

            # Follower acts
            opt_val, _, _ = self.intervention_operator_follower(
                value_fn, chi_after_leader, num_samples, follower_policy, use_policy, use_gradient
            )
            updated_values[on_both] = opt_val

        return updated_values


class ValueIteration:
    """
    Value iteration for the follower's problem

    Given leader policy π₁, iterate: V^(k+1) = 𝔖_{π₁}[V^(k)]

    Theorem 2 guarantees geometric convergence with rate e^(-γT_min).
    """

    def __init__(self,
                 bellman_op: BellmanOperator,
                 max_iterations: int = 100,
                 tolerance: float = 1e-4):
        """
        Args:
            bellman_op: Bellman operator
            max_iterations: Maximum VI iterations
            tolerance: Convergence tolerance (Bellman residual)
        """
        self.bellman_op = bellman_op
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def iterate(self,
                value_fn: Callable,
                leader_policy: Callable,
                state_samples: torch.Tensor,
                num_grid_samples: int = 20,
                follower_policy: Callable = None,
                use_policy: bool = False,
                use_gradient: bool = False) -> Tuple[float, torch.Tensor]:
        """
        Single value iteration step

        Args:
            value_fn: Current value function
            leader_policy: Leader's policy
            state_samples: Sample states for evaluation [num_samples, 5]
            num_grid_samples: Grid resolution for optimization
            follower_policy: Follower's policy (for fast mode)
            use_policy: Use neural policy instead of grid search
            use_gradient: Use gradient-based optimization

        Returns:
            bellman_residual: ||V^new - V^old||
            updated_values: New value estimates at samples
        """
        # Apply Bellman operator
        updated_values = self.bellman_op.apply_operator(
            value_fn, state_samples, leader_policy, num_grid_samples,
            follower_policy, use_policy, use_gradient
        )

        # Compute residual
        old_values = value_fn(state_samples)
        residual = torch.mean((updated_values - old_values) ** 2).sqrt().item()

        return residual, updated_values
