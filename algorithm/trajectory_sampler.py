"""
On-Policy Trajectory Sampler
=============================
Generate trajectories using current policies for proper on-policy training.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class TrajectoryBatch:
    """
    Batch of trajectory data for training.

    Contains both flow states (for value learning) and
    intervention states (for policy learning).
    """
    # Flow states: states along trajectories
    flow_states: torch.Tensor  # [num_flow, 5]

    # Intervention states: where follower acts (σ₂ = 0)
    intervention_states: torch.Tensor  # [num_interventions, 5]

    # Actions taken by follower at interventions
    follower_actions: torch.Tensor  # [num_interventions, 2] = (T₂, θ₂)

    # Rewards (for optional advantage estimation)
    flow_rewards: torch.Tensor  # [num_flow]
    intervention_rewards: torch.Tensor  # [num_interventions]
    intervention_times: torch.Tensor  # [num_interventions] times since start


class OnPolicyTrajectorySampler:
    """
    Samples on-policy trajectories for training.

    Generates trajectories by simulating the system with current policies,
    collecting states where:
    - Follower acts (σ₂ = 0)
    - States along flow dynamics
    """

    def __init__(self, system, costs, dt: float = 0.01):
        """
        Args:
            system: BufferSystem dynamics
            costs: CostFunctions
            dt: Integration timestep
        """
        self.system = system
        self.costs = costs
        self.dt = dt

    def sample_trajectories(self,
                           leader_policy,
                           follower_policy,
                           num_trajectories: int = 32,
                           max_time: float = 3.0,
                           max_steps: int = 50,
                           device: torch.device = torch.device('cpu')) -> TrajectoryBatch:
        """
        Sample on-policy trajectories.

        Args:
            leader_policy: π₁(χ) → (T₁, θ₁)
            follower_policy: π₂(χ) → (T₂, θ₂)
            num_trajectories: Number of trajectories to sample
            max_time: Maximum simulation time per trajectory
            max_steps: Maximum intervention events
            device: Torch device

        Returns:
            TrajectoryBatch with flow states and intervention states
        """
        flow_states_list = []
        intervention_states_list = []
        follower_actions_list = []
        flow_rewards_list = []
        intervention_rewards_list = []
        intervention_times_list = []

        for _ in range(num_trajectories):
            traj_data = self._simulate_single_trajectory(
                leader_policy, follower_policy, max_time, max_steps, device
            )

            flow_states_list.append(traj_data['flow_states'])
            intervention_states_list.append(traj_data['intervention_states'])
            follower_actions_list.append(traj_data['follower_actions'])
            flow_rewards_list.append(traj_data['flow_rewards'])
            intervention_rewards_list.append(traj_data['intervention_rewards'])
            intervention_times_list.append(traj_data['intervention_times'])

        # Add minimal synthetic intervention states to boost boundary coverage
        # Reduced from 4x to 1x to avoid drowning out on-policy samples
        synth_n = max(1, num_trajectories)
        x_syn = self.system.x_ref + torch.randn(synth_n, device=device) * 2.0
        sigma1_syn = torch.rand(synth_n, device=device) * (self.system.T1_max - self.system.T1_min) + self.system.T1_min
        sigma2_syn = torch.rand(synth_n, device=device) * 0.05  # near boundary for follower
        theta1_syn = torch.rand(synth_n, device=device) * (self.system.u1_max - self.system.u1_min) + self.system.u1_min
        theta2_syn = torch.rand(synth_n, device=device) * (self.system.u2_max - self.system.u2_min) + self.system.u2_min
        intervention_states_list.append(torch.stack([x_syn, sigma1_syn, theta1_syn, sigma2_syn, theta2_syn], dim=1))
        intervention_times_list.append(torch.zeros(synth_n, device=device))
        intervention_rewards_list.append(torch.zeros(synth_n, device=device))

        # Concatenate all trajectories
        # Concatenate with robustness to some trajectories having zero interventions
        def safe_cat(tensors, dim=0, shape=None):
            non_empty = [t for t in tensors if t.numel() > 0]
            if non_empty:
                return torch.cat(non_empty, dim=dim)
            if shape is None:
                return torch.empty(0, device=device)
            return torch.empty(shape, device=device)

        return TrajectoryBatch(
            flow_states=torch.cat(flow_states_list, dim=0),
            intervention_states=safe_cat(intervention_states_list, dim=0, shape=(0, 5)),
            follower_actions=safe_cat(follower_actions_list, dim=0, shape=(0, 2)),
            flow_rewards=torch.cat(flow_rewards_list, dim=0),
            intervention_rewards=safe_cat(intervention_rewards_list, dim=0),
            intervention_times=safe_cat(intervention_times_list, dim=0)
        )

    def _simulate_single_trajectory(self,
                                    leader_policy,
                                    follower_policy,
                                    max_time: float,
                                    max_steps: int,
                                    device: torch.device) -> Dict:
        """
        Simulate a single trajectory.

        Returns dict with:
            - flow_states: States sampled along flow dynamics
            - intervention_states: States where follower intervenes
            - follower_actions: Actions taken by follower
            - flow_rewards: Rewards along flow
            - intervention_rewards: Intervention costs
        """
        # Initialize random state
        x = self.system.x_ref + torch.randn(1, device=device) * 2.0

        # Sample initial clocks and controls
        sigma1 = torch.rand(1, device=device) * (self.system.T1_max - self.system.T1_min) + self.system.T1_min
        sigma2 = torch.rand(1, device=device) * (self.system.T2_max - self.system.T2_min) + self.system.T2_min
        theta1 = torch.rand(1, device=device) * (self.system.u1_max - self.system.u1_min) + self.system.u1_min
        theta2 = torch.rand(1, device=device) * (self.system.u2_max - self.system.u2_min) + self.system.u2_min

        chi = torch.stack([x[0], sigma1[0], theta1[0], sigma2[0], theta2[0]])

        flow_states = []
        intervention_states = []
        follower_actions = []
        flow_rewards = []
        intervention_rewards = []
        intervention_times = []

        time_elapsed = 0.0
        steps = 0

        while time_elapsed < max_time and steps < max_steps:
            # Current state
            x, sigma1, theta1, sigma2, theta2 = chi[0], chi[1], chi[2], chi[3], chi[4]

            # Time until next event
            tau = min(sigma1.item(), sigma2.item())

            if tau < 1e-6:  # At boundary
                # Record pre-intervention state
                current_chi = chi.unsqueeze(0)  # [1, 5]

                # Determine who acts
                leader_acts = sigma1.item() <= sigma2.item()
                follower_acts = sigma2.item() <= sigma1.item()

                if leader_acts:
                    # Leader intervenes
                    with torch.no_grad():
                        T1_new, theta1_new = leader_policy(current_chi)
                    chi[1] = T1_new[0]  # Update σ₁
                    chi[2] = theta1_new[0]  # Update θ₁

                if follower_acts:
                    # Follower intervenes - RECORD THIS
                    intervention_states.append(chi.clone())  # Append 1D tensor [5]

                    with torch.no_grad():
                        T2_new, theta2_new = follower_policy(current_chi)

                    follower_actions.append(torch.stack([T2_new[0], theta2_new[0]]))

                    # Intervention cost with state-dependent urgency
                    g2 = self.costs.trigger_cost_adversary(T2_new[0], x=chi[0])
                    intervention_rewards.append(g2)
                    intervention_times.append(torch.tensor(time_elapsed, device=device))

                    chi[3] = T2_new[0]  # Update σ₂
                    chi[4] = theta2_new[0]  # Update θ₂

                steps += 1
                continue  # Don't advance time at intervention

            # Flow dynamics until next boundary
            # Sample more states along the flow for better coverage
            num_flow_samples = min(5, max(2, int(tau / 0.5)))  # 2-5 samples per segment
            for _ in range(num_flow_samples):
                flow_states.append(chi.clone())

                # Running cost
                r2 = self.costs.running_cost_adversary(chi[0], chi[4])
                flow_rewards.append(r2)

            # Advance physical state
            x_new = self.system.analytical_solution(chi[0], chi[2], chi[4], torch.tensor(tau))

            # Update augmented state
            chi = torch.stack([
                x_new,
                torch.clamp(chi[1] - tau, min=0.0),  # σ₁
                chi[2],        # θ₁
                torch.clamp(chi[3] - tau, min=0.0),  # σ₂
                chi[4]         # θ₂
            ])

            time_elapsed += tau

        return {
            'flow_states': torch.stack(flow_states) if flow_states else torch.empty(0, 5, device=device),
            'intervention_states': torch.stack(intervention_states) if intervention_states else torch.empty(0, 5, device=device),
            'follower_actions': torch.stack(follower_actions) if follower_actions else torch.empty(0, 2, device=device),
            'flow_rewards': torch.stack(flow_rewards) if flow_rewards else torch.empty(0, device=device),
            'intervention_rewards': torch.stack(intervention_rewards) if intervention_rewards else torch.empty(0, device=device),
            'intervention_times': torch.stack(intervention_times) if intervention_times else torch.empty(0, device=device)
        }
