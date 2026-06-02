"""
Simulation and Trajectory Visualization
========================================
Run closed-loop simulations of the trained Stackelberg equilibrium
and visualize the timing exploitation patterns.

Based on Section 5.2 (Implementation and Results).
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict

from system_dynamics import BufferSystem, AugmentedState
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks


class Simulator:
    """
    Closed-loop simulator for self-triggered Stackelberg game
    """

    def __init__(self,
                 system: BufferSystem,
                 costs: CostFunctions,
                 networks: StackelbergNetworks,
                 dt: float = 0.01):
        """
        Args:
            system: System dynamics
            costs: Cost functionals
            networks: Trained policies
            dt: Integration time step
        """
        self.system = system
        self.costs = costs
        self.networks = networks
        self.dt = dt

    def simulate(self,
                 x0: float,
                 T_horizon: float = 30.0,
                 max_triggers: int = 100) -> Dict:
        """
        Run closed-loop simulation

        Args:
            x0: Initial state
            T_horizon: Simulation time horizon
            max_triggers: Maximum trigger events

        Returns:
            trajectory: Dictionary containing:
                - times: Time points
                - states: State trajectory
                - u1_seq: Defender controls
                - u2_seq: Adversary controls
                - trigger_times_1: Defender trigger instants
                - trigger_times_2: Adversary trigger instants
                - sigma1_seq: Defender's clock evolution
                - sigma2_seq: Adversary's clock evolution
        """
        device = next(self.networks.leader_policy.parameters()).device

        # Initialize
        x = torch.tensor([x0], dtype=torch.float32, device=device)
        sigma1 = torch.tensor([self.system.T1_max / 2], device=device)
        sigma2 = torch.tensor([self.system.T2_max / 2], device=device)

        # Initial policies
        chi = torch.stack([x, sigma1, torch.tensor([5.0], device=device),
                           sigma2, torch.tensor([4.0], device=device)], dim=1)
        T1, theta1 = self.networks.leader_policy.forward_augmented(chi)
        T2, theta2 = self.networks.follower_policy(chi)

        sigma1 = T1.clone()
        sigma2 = T2.clone()

        # Storage
        times = [0.0]
        states = [x0]
        u1_seq = [theta1.item()]
        u2_seq = [theta2.item()]
        sigma1_seq = [sigma1.item()]
        sigma2_seq = [sigma2.item()]

        trigger_times_1 = [0.0]
        trigger_times_2 = [0.0]
        trigger_T1 = [T1.item()]
        trigger_T2 = [T2.item()]

        t = 0.0
        num_triggers = 0

        while t < T_horizon and num_triggers < max_triggers:
            # Time to next trigger
            tau = min(sigma1.item(), sigma2.item())
            tau = min(tau, T_horizon - t)  # Don't exceed horizon

            # Integrate dynamics
            num_steps = max(int(tau / self.dt), 1)
            dt_actual = tau / num_steps

            for _ in range(num_steps):
                x = self.system.step_rk4(x, theta1, theta2, dt_actual)
                t += dt_actual
                sigma1 -= dt_actual
                sigma2 -= dt_actual

                # Record
                times.append(t)
                states.append(x.item())
                u1_seq.append(theta1.item())
                u2_seq.append(theta2.item())
                sigma1_seq.append(sigma1.item())
                sigma2_seq.append(sigma2.item())

            # Check who triggered
            leader_triggered = sigma1.item() <= 1e-6
            follower_triggered = sigma2.item() <= 1e-6

            if leader_triggered or follower_triggered:
                num_triggers += 1

                # Update augmented state (ensure all tensors have shape [1])
                chi = torch.stack([
                    x.view(1),
                    sigma1.view(1),
                    theta1.view(1) if theta1.dim() > 0 else theta1.unsqueeze(0),
                    sigma2.view(1),
                    theta2.view(1) if theta2.dim() > 0 else theta2.unsqueeze(0)
                ], dim=1)

                if leader_triggered:
                    T1, theta1 = self.networks.leader_policy.forward_augmented(chi)
                    sigma1 = T1.clone()
                    trigger_times_1.append(t)
                    trigger_T1.append(T1.item())

                if follower_triggered:
                    T2, theta2 = self.networks.follower_policy(chi)
                    sigma2 = T2.clone()
                    trigger_times_2.append(t)
                    trigger_T2.append(T2.item())

        trajectory = {
            'times': np.array(times),
            'states': np.array(states),
            'u1_seq': np.array(u1_seq),
            'u2_seq': np.array(u2_seq),
            'sigma1_seq': np.array(sigma1_seq),
            'sigma2_seq': np.array(sigma2_seq),
            'trigger_times_1': np.array(trigger_times_1),
            'trigger_times_2': np.array(trigger_times_2),
            'trigger_T1': np.array(trigger_T1),
            'trigger_T2': np.array(trigger_T2),
        }

        return trajectory

    def compute_cost(self, trajectory: Dict, player: int) -> float:
        """
        Compute total discounted cost from a trajectory

        Args:
            trajectory: Simulation result
            player: 1 for defender, 2 for adversary

        Returns:
            Total cost
        """
        times = trajectory['times']
        states = trajectory['states']
        u1_seq = trajectory['u1_seq']
        u2_seq = trajectory['u2_seq']

        # Running cost integration
        if player == 1:
            running_costs = self.costs.running_cost_defender(
                torch.tensor(states), torch.tensor(u1_seq)
            ).numpy()
            trigger_times = trajectory['trigger_times_1']
            trigger_T = trajectory['trigger_T1']
        else:
            running_costs = self.costs.running_cost_adversary(
                torch.tensor(states), torch.tensor(u2_seq)
            ).numpy()
            trigger_times = trajectory['trigger_times_2']
            trigger_T = trajectory['trigger_T2']

        # Trapezoidal integration
        dt = np.diff(times)
        discount = np.exp(-self.costs.gamma * times)
        integrand = 0.5 * (running_costs[:-1] * discount[:-1] +
                           running_costs[1:] * discount[1:])
        running_total = np.sum(integrand * dt)

        # Trigger costs (with state-dependent urgency)
        trigger_discount = np.exp(-self.costs.gamma * trigger_times)

        # Interpolate states at trigger times
        trigger_states = np.interp(trigger_times, times, states)

        if player == 1:
            trigger_costs = self.costs.trigger_cost_defender(
                torch.tensor(trigger_T),
                x=torch.tensor(trigger_states)
            ).numpy()
        else:
            trigger_costs = self.costs.trigger_cost_adversary(
                torch.tensor(trigger_T),
                x=torch.tensor(trigger_states)
            ).numpy()
        trigger_total = np.sum(trigger_discount * trigger_costs)

        return running_total + trigger_total


class PeriodicBaseline:
    """
    Periodic baseline controller for comparison

    Leader triggers at fixed period T₁ = const
    Adversary still best-responds (or also periodic)
    """

    def __init__(self,
                 system: BufferSystem,
                 costs: CostFunctions,
                 T1_periodic: float = 2.0,
                 T2_periodic: float = 2.0):
        """
        Args:
            system: System dynamics
            costs: Cost functionals
            T1_periodic: Fixed defender period
            T2_periodic: Fixed adversary period
        """
        self.system = system
        self.costs = costs
        self.T1_periodic = T1_periodic
        self.T2_periodic = T2_periodic

    def simulate(self, x0: float, T_horizon: float = 30.0) -> Dict:
        """Simulate periodic controller"""
        # Simple implementation: both use constant dwell times and LQR-like control
        times = [0.0]
        states = [x0]

        # Constant controls (simple heuristic)
        theta1 = 5.0
        theta2 = 3.0
        u1_seq = [theta1]
        u2_seq = [theta2]

        trigger_times_1 = []
        trigger_times_2 = []

        t = 0.0
        x = x0
        dt = 0.01

        sigma1 = self.T1_periodic
        sigma2 = self.T2_periodic

        while t < T_horizon:
            # Integrate
            x_torch = torch.tensor([x])
            theta1_torch = torch.tensor([theta1])
            theta2_torch = torch.tensor([theta2])
            x = self.system.step_rk4(x_torch, theta1_torch, theta2_torch, dt).item()

            t += dt
            sigma1 -= dt
            sigma2 -= dt

            times.append(t)
            states.append(x)
            u1_seq.append(theta1)
            u2_seq.append(theta2)

            # Trigger
            if sigma1 <= 0:
                sigma1 = self.T1_periodic
                trigger_times_1.append(t)
                # Update control (simple proportional)
                theta1 = np.clip(5.0 + 0.5 * (self.costs.x_ref - x),
                                 self.system.u1_min, self.system.u1_max)

            if sigma2 <= 0:
                sigma2 = self.T2_periodic
                trigger_times_2.append(t)
                # Adversary tries to push away from reference
                theta2 = np.clip(3.0 + 0.3 * (x - self.costs.x_ref),
                                 self.system.u2_min, self.system.u2_max)

        return {
            'times': np.array(times),
            'states': np.array(states),
            'u1_seq': np.array(u1_seq),
            'u2_seq': np.array(u2_seq),
            'trigger_times_1': np.array(trigger_times_1),
            'trigger_times_2': np.array(trigger_times_2),
        }


def plot_results(trajectory: Dict, trajectory_baseline: Dict = None,
                 save_path: str = None):
    """
    Visualize simulation results

    Args:
        trajectory: Stackelberg trajectory
        trajectory_baseline: Optional baseline trajectory
        save_path: Path to save figure
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    times = trajectory['times']
    states = trajectory['states']
    u1_seq = trajectory['u1_seq']
    u2_seq = trajectory['u2_seq']
    sigma1_seq = trajectory['sigma1_seq']
    sigma2_seq = trajectory['sigma2_seq']

    # Plot 1: State trajectory
    ax = axes[0]
    ax.plot(times, states, 'b-', linewidth=2, label='Stackelberg')
    if trajectory_baseline is not None:
        ax.plot(trajectory_baseline['times'], trajectory_baseline['states'],
                'r--', linewidth=2, label='Periodic Baseline')
    ax.axhline(5.0, color='gray', linestyle=':', alpha=0.7, label='Reference')
    ax.set_ylabel('State $x(t)$', fontsize=12)
    ax.legend(loc='upper right')
    ax.set_title('Buffer Level Evolution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Plot 2: Control inputs
    ax = axes[1]
    ax.plot(times, u1_seq, 'g-', linewidth=2, label='Defender $u_1$')
    ax.plot(times, u2_seq, 'm-', linewidth=2, label='Adversary $u_2$')
    if trajectory_baseline is not None:
        ax.plot(trajectory_baseline['times'], trajectory_baseline['u1_seq'],
                'g--', alpha=0.6, linewidth=1.5, label='Baseline $u_1$')
        ax.plot(trajectory_baseline['times'], trajectory_baseline['u2_seq'],
                'm--', alpha=0.6, linewidth=1.5, label='Baseline $u_2$')
    ax.set_ylabel('Controls $u_i(t)$', fontsize=12)
    ax.legend(loc='upper right')
    ax.set_title('Control Actions', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Plot 3: Clocks (timing information)
    ax = axes[2]
    ax.plot(times, sigma1_seq, 'b-', linewidth=2, label='Defender Clock $\\sigma_1$')
    ax.plot(times, sigma2_seq, 'r-', linewidth=2, label='Adversary Clock $\\sigma_2$')
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Residual Time $\\sigma_i(t)$', fontsize=12)
    ax.legend(loc='upper right')
    ax.set_title('Self-Triggered Clocks', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Plot 4: Trigger events
    ax = axes[3]
    trigger_times_1 = trajectory['trigger_times_1']
    trigger_times_2 = trajectory['trigger_times_2']

    ax.vlines(trigger_times_1, 0, 1, colors='blue', linewidth=2,
              label=f'Defender Triggers (n={len(trigger_times_1)})')
    ax.vlines(trigger_times_2, 1, 2, colors='red', linewidth=2,
              label=f'Adversary Triggers (n={len(trigger_times_2)})')

    if trajectory_baseline is not None:
        ax.vlines(trajectory_baseline['trigger_times_1'], 0, 0.5,
                  colors='cyan', linewidth=1, alpha=0.6,
                  label=f'Baseline Defender (n={len(trajectory_baseline["trigger_times_1"])})')
        ax.vlines(trajectory_baseline['trigger_times_2'], 1.5, 2,
                  colors='orange', linewidth=1, alpha=0.6,
                  label=f'Baseline Adversary (n={len(trajectory_baseline["trigger_times_2"])})')

    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(['Defender', 'Adversary'])
    ax.set_xlabel('Time $t$ [s]', fontsize=12)
    ax.set_ylabel('Player', fontsize=12)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_title('Trigger Events', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig


def plot_training_history(history: Dict, save_path: str = None):
    """
    Plot training convergence

    Args:
        history: Training metrics from StackelbergSolver.train()
        save_path: Path to save figure
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Leader cost
    ax = axes[0]
    ax.plot(history['leader_cost'], 'b-', linewidth=2)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Leader Cost $J_1$', fontsize=12)
    ax.set_title('Leader Objective Convergence', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Bellman residual
    ax = axes[1]
    ax.semilogy(history['bellman_residual'], 'r-', linewidth=2)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Bellman Residual (log scale)', fontsize=12)
    ax.set_title('Follower Value Iteration Convergence', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")

    return fig
