"""
Stackelberg Bi-Level Optimization Solver
=========================================
Implements the hierarchical solution for self-triggered games.

Leader (Defender): Chooses policy π₁ to minimize J₁
Follower (Adversary): Best-responds with π₂*(·; π₁) to minimize J₂

Based on Section 4.3 (ADP framework) and Proposition 2 (Implicit Differentiation).
"""

import torch
import torch.optim as optim
from typing import Tuple, Dict, List
import numpy as np

from system_dynamics import BufferSystem, AugmentedState
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks
from bellman_operator import BellmanOperator, ValueIteration
from trajectory_sampler import OnPolicyTrajectorySampler
from target_network import TargetNetwork


class StackelbergSolver:
    """
    Bi-level optimization for Stackelberg self-triggered games

    Outer loop: Leader updates π₁ via policy gradient
    Inner loop: Follower solves fixed-point V₂* = 𝔖_{π₁}[V₂*] via value iteration
    """

    def __init__(self,
                 system: BufferSystem,
                 costs: CostFunctions,
                 networks: StackelbergNetworks,
                 lr_leader: float = 1e-3,
                 lr_follower: float = 5e-4,  # Reduced from 1e-3
                 lr_follower_policy: float = None,
                 inner_iterations: int = 50,
                 num_state_samples: int = 256,
                 num_grid_samples: int = 15,
                 dt: float = 0.01,
                 num_trajectories: int = 64):
        """
        Args:
            system: System dynamics
            costs: Cost functionals
            networks: Neural network approximators (minimal architecture)
            lr_leader: Learning rate for leader
            lr_follower: Learning rate for follower
            inner_iterations: Value iteration steps per outer iteration
            num_state_samples: Batch size for state sampling
            num_grid_samples: Grid resolution for intervention operator (legacy)
            dt: Integration time step
            num_trajectories: Number of on-policy trajectories to sample
        """
        self.system = system
        self.costs = costs
        self.networks = networks
        self.num_state_samples = num_state_samples
        self.num_grid_samples = num_grid_samples
        self.dt = dt
        self.num_trajectories = num_trajectories
        if lr_follower_policy is None:
            lr_follower_policy = lr_follower  # Same as critic (was 0.2x slower)

        # Bellman operator
        self.bellman_op = BellmanOperator(system, costs, dt)

        # Value iteration
        self.value_iteration = ValueIteration(
            self.bellman_op,
            max_iterations=inner_iterations,
            tolerance=1e-4
        )

        # On-policy trajectory sampler
        self.trajectory_sampler = OnPolicyTrajectorySampler(system, costs, dt)

        # Target network for follower value to reduce oscillations
        self.target_value_net = TargetNetwork(self.networks.follower.value_net, tau=0.01)

        # Optimizers
        self.optimizer_leader = optim.Adam(
            self.networks.leader_policy.parameters(),
            lr=lr_leader
        )
        # Split follower optimizers to avoid cross-updating actor/critic
        # CRITICAL FIX: param_encoder only in CRITIC optimizer
        # Actor and critic were fighting over param_encoder, causing divergence
        self.optimizer_follower_value = optim.Adam(
            list(self.networks.follower.value_net.parameters()) +
            list(self.networks.follower.param_encoder.parameters()),
            lr=lr_follower
        )
        self.optimizer_follower_policy = optim.Adam(
            self.networks.follower.policy_net.parameters(),  # NO param_encoder!
            lr=lr_follower_policy
        )

    def sample_states(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        Sample random augmented states for training

        Args:
            num_samples: Number of samples
            device: Torch device

        Returns:
            Sampled states [num_samples, 5]
        """
        # Sample physical state around reference
        x = self.costs.x_ref + torch.randn(num_samples, device=device) * 3.0

        # Sample clocks uniformly in their ranges
        sigma1 = torch.rand(num_samples, device=device) * \
                 (self.system.T1_max - self.system.T1_min) + self.system.T1_min
        sigma2 = torch.rand(num_samples, device=device) * \
                 (self.system.T2_max - self.system.T2_min) + self.system.T2_min

        # Sample held controls uniformly
        theta1 = torch.rand(num_samples, device=device) * \
                 (self.system.u1_max - self.system.u1_min) + self.system.u1_min
        theta2 = torch.rand(num_samples, device=device) * \
                 (self.system.u2_max - self.system.u2_min) + self.system.u2_min

        # Stack into augmented state
        chi = torch.stack([x, sigma1, theta1, sigma2, theta2], dim=1)
        return chi

    def inner_loop_actor_critic(self, num_iterations: int = 50, verbose: bool = False,
                                 critic_steps_per_actor: int = 20,
                                 early_stopping: bool = True,
                                 early_stop_patience: int = 3) -> float:
        """
        On-Policy Actor-Critic for Follower's Problem

        Given fixed leader policy π₁:

        CRITIC: Learn V₂ by minimizing HJB residual on flow states
            V₂(χ) ≈ 𝔖_{π₁,π₂}[V₂](χ)  for χ ~ trajectories

        ACTOR: Learn π₂ by minimizing one-step cost at intervention states
            π₂(χ) = argmin_{T₂,θ₂} { g₂(T₂) + V₂(χ⁺) }  for χ with σ₂=0

        Args:
            num_iterations: Number of actor-critic update cycles
            verbose: Print progress
            critic_steps_per_actor: Ratio of critic to actor updates (default: 20:1)
            early_stopping: Stop if policy stops improving (default: True)
            early_stop_patience: Number of checks without improvement before stopping (default: 3)

        Returns:
            Final Bellman residual
        """
        device = next(self.networks.follower.parameters()).device

        if verbose:
            print(f"    Inner loop (On-Policy Actor-Critic, {critic_steps_per_actor}:1 ratio):")

        # Early stopping state
        best_policy_variation = 0.0
        checks_without_improvement = 0
        check_frequency = 20  # Check every 20 iterations

        residual = 0.0
        # Start actor after critic has some initial convergence
        actor_start_iter = max(0, int(num_iterations * 0.2))  # Start at 20% through training

        # ========================================
        # SAMPLE ON-POLICY TRAJECTORIES - resample periodically for actor freshness
        # ========================================
        resample_frequency = max(20, num_iterations // 20)  # Resample every 5% of training
        trajectories = None

        for iteration in range(num_iterations):
            # Resample trajectories periodically to give actor fresh data
            if iteration % resample_frequency == 0:
                trajectories = self.trajectory_sampler.sample_trajectories(
                    leader_policy=lambda chi: self.networks.leader_policy.forward_augmented(chi),
                    follower_policy=lambda chi: self.networks.follower_policy(chi),
                    num_trajectories=self.num_trajectories,
                    max_time=4.0,
                    max_steps=25,
                    device=device
                )
                if verbose and iteration == 0:
                    print(f"    Initial sample: {trajectories.flow_states.shape[0]} flow states, "
                          f"{trajectories.intervention_states.shape[0]} interventions (resampling every {resample_frequency} iters)")

            # ========================================
            # CRITIC UPDATES: Train on flow states AND intervention boundary
            # ========================================

            critic_loss_avg = 0.0
            for _ in range(critic_steps_per_actor):
                # Sample batch from flow states - use what we have!
                if trajectories.flow_states.shape[0] < 10:
                    if verbose:
                        print(f"      Warning: Only {trajectories.flow_states.shape[0]} flow states, skipping critic")
                    continue

                batch_size = min(self.num_state_samples, trajectories.flow_states.shape[0])
                indices = torch.randperm(trajectories.flow_states.shape[0])[:batch_size]
                state_samples = trajectories.flow_states[indices]

                # FIX 1: Include intervention states (σ₂≈0) where actor makes decisions
                if trajectories.intervention_states.shape[0] > 0:
                    num_intervention = min(batch_size // 3, trajectories.intervention_states.shape[0])
                    int_idx = torch.randperm(trajectories.intervention_states.shape[0])[:num_intervention]
                    intervention_samples = trajectories.intervention_states[int_idx]
                    state_samples = torch.cat([state_samples, intervention_samples], dim=0)

                # FIX 2: Add synthetic boundary states (σ₂≈0) with varied θ₂, σ₁
                num_boundary = batch_size // 4
                boundary_states = self.sample_states(num_boundary, device)
                boundary_states[:, 3] = torch.rand(num_boundary, device=device) * 0.05  # σ₂ ≈ 0 (intervention boundary)
                boundary_states[:, 4] = torch.rand(num_boundary, device=device) * (self.system.u2_max - self.system.u2_min) + self.system.u2_min  # varied θ₂
                state_samples = torch.cat([state_samples, boundary_states], dim=0)

                # FIX 3: Still augment with some flow-region synthetic states for σ₂ coverage
                num_synth = batch_size // 6
                synth_states = state_samples[:num_synth].clone()
                synth_states[:, 3] = torch.rand(num_synth, device=device) * (self.system.T2_max - self.system.T2_min) + self.system.T2_min  # σ₂
                synth_states[:, 4] = torch.rand(num_synth, device=device) * (self.system.u2_max - self.system.u2_min) + self.system.u2_min  # θ₂
                state_samples = torch.cat([state_samples, synth_states], dim=0)

                # Compute Bellman targets using current policies
                with torch.no_grad():
                    leader_policy = lambda chi: self.networks.leader_policy.forward_augmented(chi)
                    follower_policy = lambda chi: self.networks.follower_policy(chi)
                    # Use current value network directly (target network was causing collapse to constant)
                    value_fn = lambda chi: self.networks.follower_value(chi)

                    # Apply Bellman operator
                    target_values = self.bellman_op.apply_operator(
                        value_fn, state_samples, leader_policy,
                        num_samples=0,
                        follower_policy=follower_policy,
                        use_policy=True,
                        use_gradient=False
                    )

                    # Compute residual (only on last critic step)
                    if _ == critic_steps_per_actor - 1:
                        current_values = self.networks.follower_value(state_samples)
                        residual = torch.mean((target_values - current_values) ** 2).sqrt().item()

                # Update critic (value network)
                self.optimizer_follower_value.zero_grad()
                predicted_values = self.networks.follower_value(state_samples)
                critic_loss = torch.mean((predicted_values - target_values) ** 2)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.networks.follower.value_net.parameters(), 1.0)
                self.optimizer_follower_value.step()
                # Target network disabled - was causing value collapse
                # self.target_value_net.update()

                critic_loss_avg += critic_loss.item()

            critic_loss_avg /= critic_steps_per_actor

            # ========================================
            # ACTOR UPDATE: Train on intervention states
            # ========================================

            actor_loss = 0.0
            if iteration >= actor_start_iter:
                # Real intervention samples (may be few)
                real_count = trajectories.intervention_states.shape[0]
                # Synthetic boundary samples - only add if we need them
                # Reduce synthetic data to prevent drowning out on-policy samples
                synth_batch = max(0, min(self.num_state_samples // 4, self.num_state_samples - real_count))
                device = trajectories.flow_states.device
                if synth_batch > 0:
                    synthetic = self.sample_states(synth_batch, device)
                    synthetic[:, 3] = torch.rand(synth_batch, device=device) * 0.05  # σ₂ ≈ 0
                    synthetic[:, 1] = torch.clamp(synthetic[:, 1], min=self.system.T1_min)  # σ₁ > 0
                    synthetic_times = torch.zeros(synth_batch, device=device)
                else:
                    synthetic = None

                if real_count > 0:
                    idx_real = torch.randperm(real_count)[:min(real_count, self.num_state_samples)]
                    real_samples = trajectories.intervention_states[idx_real]
                    real_times = trajectories.intervention_times[idx_real]
                    if synthetic is not None:
                        boundary_samples = torch.cat([real_samples, synthetic], dim=0)
                        boundary_times = torch.cat([real_times, synthetic_times], dim=0)
                    else:
                        boundary_samples = real_samples
                        boundary_times = real_times
                    batch_size = boundary_samples.shape[0]
                elif synthetic is not None:
                    batch_size = synth_batch
                    boundary_samples = synthetic
                    boundary_times = synthetic_times
                else:
                    # Skip this actor update if no data
                    continue

                # Ensure batch dimension is preserved
                if boundary_samples.dim() == 1:
                    boundary_samples = boundary_samples.unsqueeze(0)
                    boundary_times = boundary_times.unsqueeze(0)

                self.optimizer_follower_policy.zero_grad()

                # Follower chooses (T₂, θ₂)
                T2, theta2 = self.networks.follower_policy(boundary_samples)

                # Compute post-intervention state
                chi_next = boundary_samples.clone()
                chi_next[:, 3] = T2       # σ₂ ← T₂
                chi_next[:, 4] = theta2   # θ₂ ← new control

                # One-step cost: g₂(T₂, x) + V₂(χ⁺) with state-dependent urgency
                trigger_cost = self.costs.trigger_cost_adversary(T2, x=boundary_samples[:, 0])
                discount = torch.exp(-self.costs.gamma * boundary_times)
                value_next = self.networks.follower_value(chi_next)
                actor_loss = torch.mean(discount * (trigger_cost + value_next))

                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.networks.follower.policy_net.parameters(), 1.0)
                self.optimizer_follower_policy.step()

                actor_loss = actor_loss.item()

            if verbose and (iteration % 10 == 0 or iteration == num_iterations - 1):
                # Compute value function statistics for diagnostics
                with torch.no_grad():
                    val_sample = trajectories.flow_states[:min(100, trajectories.flow_states.shape[0])]
                    if val_sample.shape[0] > 0:
                        vals = self.networks.follower_value(val_sample)
                        val_mean, val_std = vals.mean().item(), vals.std().item()
                        print(f"      Step {iteration:3d}/{num_iterations}: "
                              f"Residual={residual:.4f}, "
                              f"Critic={critic_loss_avg:.4f}, "
                              f"Actor={actor_loss:.4f}, "
                              f"V(μ/σ)=({val_mean:.1f}/{val_std:.1f})")
                    else:
                        print(f"      Step {iteration:3d}/{num_iterations}: "
                              f"Residual={residual:.4f}, "
                              f"Critic={critic_loss_avg:.4f}, "
                              f"Actor={actor_loss:.4f}")

            # Early stopping check
            if early_stopping and iteration >= actor_start_iter and iteration % check_frequency == 0:
                # Check policy variation across states
                with torch.no_grad():
                    test_states = torch.tensor([
                        [0.0, 2.0, 5.0, 0.0, 4.0],
                        [2.0, 2.0, 5.0, 0.0, 4.0],
                        [5.0, 2.0, 5.0, 0.0, 4.0],
                        [8.0, 2.0, 5.0, 0.0, 4.0],
                        [10.0, 2.0, 5.0, 0.0, 4.0]
                    ], device=device)

                    T2_vals, theta2_vals = [], []
                    for state in test_states:
                        T2, theta2 = self.networks.follower_policy(state.unsqueeze(0))
                        T2_vals.append(T2.item())
                        theta2_vals.append(theta2.item())

                    T2_variation = max(T2_vals) - min(T2_vals)
                    theta2_variation = max(theta2_vals) - min(theta2_vals)
                    total_variation = T2_variation + theta2_variation

                    # Check if policy variation is improving
                    if total_variation > best_policy_variation:
                        best_policy_variation = total_variation
                        checks_without_improvement = 0
                    else:
                        checks_without_improvement += 1

                    if verbose:
                        print(f"      [Early stop check: variation={total_variation:.4f}, "
                              f"best={best_policy_variation:.4f}, patience={checks_without_improvement}/{early_stop_patience}]")

                    # Stop if residual is reasonable and policy stopped improving
                    if checks_without_improvement >= early_stop_patience and residual < 50.0:
                        if verbose:
                            print(f"      ✓ Early stopping at iteration {iteration}: "
                                  f"Policy variation plateaued at {best_policy_variation:.4f}")
                        break

        return residual

    def outer_loop_step(self) -> Tuple[float, Dict[str, float]]:
        """
        Outer loop: Update leader policy via policy gradient

        Compute ∇_ξ J₁(ξ, ω*(ξ)) where ω* is follower's equilibrium

        Returns:
            leader_cost: Current leader objective value
            metrics: Dictionary of training metrics
        """
        device = next(self.networks.leader_policy.parameters()).device

        # Sample initial states
        initial_states = self.sample_states(self.num_state_samples, device)

        # Simulate trajectories and compute leader's cost
        self.optimizer_leader.zero_grad()

        total_cost = self._compute_leader_cost(initial_states)

        # Backward pass
        total_cost.backward()
        self.optimizer_leader.step()

        metrics = {
            'leader_cost': total_cost.item(),
        }

        return total_cost.item(), metrics

    def _compute_leader_cost(self, initial_states: torch.Tensor,
                             horizon: int = 5,
                             use_implicit_grad: bool = True) -> torch.Tensor:
        """
        Estimate leader's cost via Monte Carlo rollouts

        J₁ = 𝔼[∫₀^∞ e^(-γt) r₁(x(t), u₁(t)) dt + Σ e^(-γτ_k) g₁(T_k)]

        Args:
            initial_states: Starting states [batch, 5]
            horizon: Number of trigger events to simulate
            use_implicit_grad: Enable gradients through follower (better approximation to IFT)

        Returns:
            Average cost
        """
        batch_size = initial_states.shape[0]
        device = initial_states.device

        chi = initial_states.clone()
        total_cost = torch.zeros(batch_size, device=device)
        time_elapsed = torch.zeros(batch_size, device=device)
        min_tau = min(self.system.T1_min, self.system.T2_min)
        delta = self.system.delta
        gamma = self.costs.gamma
        alpha1 = self.costs.alpha1
        x_ref = self.costs.x_ref

        for _ in range(horizon):
            sigma1 = chi[:, 1]
            sigma2 = chi[:, 3]
            tau = torch.minimum(sigma1, sigma2)
            tau_eff = torch.clamp(tau, min=min_tau)

            # Integrate running cost until next trigger
            exp_d = torch.exp(-delta * tau_eff)
            x0 = chi[:, 0]
            theta1 = chi[:, 2]
            theta2 = chi[:, 4]
            B = (theta1 - theta2) / delta
            A = x0 - B
            B_minus_ref = B - x_ref

            k1 = gamma + 2 * delta
            k2 = gamma + delta
            discount_start = torch.exp(-gamma * time_elapsed)

            term1 = A.pow(2) * (1 - torch.exp(-k1 * tau_eff)) / k1
            term2 = 2 * A * B_minus_ref * (1 - torch.exp(-k2 * tau_eff)) / k2
            term3 = B_minus_ref.pow(2) * (1 - torch.exp(-gamma * tau_eff)) / gamma
            term4 = alpha1 * theta1.pow(2) * (1 - torch.exp(-gamma * tau_eff)) / gamma
            running_cost = (term1 + term2 + term3 + term4) * discount_start

            total_cost = total_cost + running_cost

            # Update time
            time_elapsed = time_elapsed + tau_eff

            # Update augmented state without in-place ops
            x_tau = exp_d * x0 + B * (1 - exp_d)
            chi_new = torch.stack([
                x_tau,
                torch.clamp(sigma1 - tau_eff, min=0.0),  # σ₁
                theta1,                                  # θ₁
                torch.clamp(sigma2 - tau_eff, min=0.0),  # σ₂
                theta2                                   # θ₂
            ], dim=1)

            # Determine who acts
            leader_acts = (chi_new[:, 1] <= 1e-6)
            follower_acts = (chi_new[:, 3] <= 1e-6)

            # Leader acts
            if leader_acts.any():
                T1_new, theta1_new = self.networks.leader_policy.forward_augmented(chi_new[leader_acts])

                # Add trigger cost with state-dependent urgency
                trigger_cost = self.costs.trigger_cost_defender(T1_new, x=chi_new[leader_acts, 0])
                discount = torch.exp(-self.costs.gamma * time_elapsed[leader_acts])
                total_cost[leader_acts] = total_cost[leader_acts] + discount * trigger_cost

                # Reset
                chi_new[leader_acts, 1] = T1_new
                chi_new[leader_acts, 2] = theta1_new

            # Follower acts (enable gradient if use_implicit_grad=True)
            if follower_acts.any():
                if use_implicit_grad:
                    # Let gradients flow through follower's response
                    # This approximates the implicit function theorem
                    T2_new, theta2_new = self.networks.follower_policy(chi_new[follower_acts])
                else:
                    # Block gradients (original naive implementation)
                    with torch.no_grad():
                        T2_new, theta2_new = self.networks.follower_policy(chi_new[follower_acts])

                # Reset
                chi_new[follower_acts, 3] = T2_new
                chi_new[follower_acts, 4] = theta2_new

            # Update physical state
            x_tau = exp_d * x0 + B * (1 - exp_d)
            chi_new[:, 0] = x_tau

            chi = chi_new

        return torch.mean(total_cost)

    def train(self,
              num_outer_iterations: int = 100,
              inner_iterations_per_outer: int = 20,
              verbose: bool = True,
              verbose_inner: bool = False,
              save_freq: int = 50,
              save_dir: str = None) -> Dict[str, List[float]]:
        """
        Full bi-level training loop

        Args:
            num_outer_iterations: Number of leader updates
            inner_iterations_per_outer: VI steps per leader update
            verbose: Print progress
            verbose_inner: Print inner loop progress
            save_freq: Save checkpoint every N iterations (0 = no intermediate saves)
            save_dir: Directory to save checkpoints

        Returns:
            history: Training metrics
        """
        history = {
            'leader_cost': [],
            'bellman_residual': []
        }

        for iteration in range(num_outer_iterations):
            # Inner loop: Solve follower's problem via actor-critic
            residual = self.inner_loop_actor_critic(inner_iterations_per_outer, verbose=verbose_inner)
            history['bellman_residual'].append(residual)

            # Outer loop: Update leader with hypergradients
            leader_cost, metrics = self.outer_loop_step()
            history['leader_cost'].append(leader_cost)

            if verbose:
                print(f"Iteration {iteration:3d} | "
                      f"Leader Cost: {leader_cost:.4f} | "
                      f"Bellman Residual: {residual:.6f}")

            # Save checkpoint
            if save_freq > 0 and save_dir and (iteration + 1) % save_freq == 0:
                checkpoint_path = f"{save_dir}/checkpoint_iter_{iteration+1}.pt"
                self.save_checkpoint(checkpoint_path, iteration, history)
                if verbose:
                    print(f"  → Checkpoint saved: {checkpoint_path}")

        return history

    def save_checkpoint(self, filepath: str, iteration: int, history: Dict) -> None:
        """
        Save model checkpoint

        Args:
            filepath: Path to save checkpoint
            iteration: Current iteration number
            history: Training history
        """
        checkpoint = {
            'iteration': iteration,
            'leader_policy_state_dict': self.networks.leader_policy.state_dict(),
            'follower_state_dict': self.networks.follower.state_dict(),
            'optimizer_leader_state_dict': self.optimizer_leader.state_dict(),
            'optimizer_follower_value_state_dict': self.optimizer_follower_value.state_dict(),
            'optimizer_follower_policy_state_dict': self.optimizer_follower_policy.state_dict(),
            'history': history,
        }
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath: str) -> Tuple[int, Dict]:
        """
        Load model checkpoint

        Args:
            filepath: Path to checkpoint file

        Returns:
            iteration: Iteration number when checkpoint was saved
            history: Training history
        """
        checkpoint = torch.load(filepath)

        self.networks.leader_policy.load_state_dict(checkpoint['leader_policy_state_dict'])
        self.networks.follower.load_state_dict(checkpoint['follower_state_dict'])

        self.optimizer_leader.load_state_dict(checkpoint['optimizer_leader_state_dict'])
        self.optimizer_follower_value.load_state_dict(checkpoint['optimizer_follower_value_state_dict'])
        if 'optimizer_follower_policy_state_dict' in checkpoint:
            self.optimizer_follower_policy.load_state_dict(checkpoint['optimizer_follower_policy_state_dict'])

        return checkpoint['iteration'], checkpoint['history']

    def save_models(self, save_dir: str) -> None:
        """
        Save only the trained models (without optimizer states)

        Args:
            save_dir: Directory to save models
        """
        import os
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.networks.leader_policy.state_dict(),
                   f"{save_dir}/leader_policy.pt")
        torch.save(self.networks.follower.state_dict(),
                   f"{save_dir}/follower.pt")

        print(f"\nModels saved to {save_dir}/:")
        print(f"  - leader_policy.pt")
        print(f"  - follower.pt (param_encoder + policy_net + value_net)")

    def load_models(self, save_dir: str) -> None:
        """
        Load trained models

        Args:
            save_dir: Directory containing saved models
        """
        self.networks.leader_policy.load_state_dict(
            torch.load(f"{save_dir}/leader_policy.pt"))
        self.networks.follower.load_state_dict(
            torch.load(f"{save_dir}/follower.pt"))

        print(f"Models loaded from {save_dir}/")
