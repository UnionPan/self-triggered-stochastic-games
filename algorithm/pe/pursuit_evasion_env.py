"""
Gym environment for pursuit-evasion game with self-triggered control
- Evader: Fixed periodic LQ-Nash leader
- Pursuer: Learnable self-triggered follower
"""

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from relative_double_integrator import RelativeDoubleIntegrator, running_cost_pursuer
from game_riccati import compute_game_riccati


class PursuitEvasionEnv(gym.Env):
    """
    Pursuit-Evasion environment for self-triggered control learning.

    Observation: χ = [px, py, vx, vy, σ₁, σ₂, u1x, u1y, u2x, u2y] (10D)
    Action: [T1, u1x, u1y] (3D continuous)
        - T1: Next trigger time for pursuer [T_min, T_max]
        - u1x, u1y: Control acceleration [-a_max, a_max]

    Episode terminates when:
    - Pursuer catches evader (distance < catch_tol)
    - Time exceeds max_time
    - Too many triggers (> 100)
    """

    def __init__(self, device='cpu', dt=0.01, max_time=12.0, trigger_cost=6.0, catch_tol=0.3,
                 adaptive_evader=True, evader_aggr=0.7):
        super().__init__()

        self.device = torch.device(device)
        self.dt = dt
        self.max_time = max_time
        self.trigger_cost = trigger_cost
        self.catch_tol = catch_tol

        # System dynamics
        self.system = RelativeDoubleIntegrator(
            a1_max=1.4, a2_max=0.7,
            T1_bounds=(0.2, 10.0), T2_bounds=(0.2, 10.0)
        )

        # LQ-Nash Riccati solution for evader
        P_np = compute_game_riccati((1.0, 1.0, 0.0), qv=8.0, r1=1.0, r2=2.0)
        self.P = torch.tensor(P_np, dtype=torch.float32, device=self.device)
        self.B2T = torch.tensor([[0, 0, -1, 0], [0, 0, 0, -1]],
                                dtype=torch.float32, device=self.device)

        # Evader policy parameters
        self.evader_T = 3.0  # Nominal dwell
        self.adaptive_evader = adaptive_evader
        self.evader_aggr = evader_aggr

        # Gym spaces
        # Observation: [px, py, vx, vy, σ₁, σ₂, u1x, u1y, u2x, u2y]
        self.observation_space = spaces.Box(
            low=np.array([-15, -15, -5, -5, 0, 0, -2, -2, -2, -2]),
            high=np.array([15, 15, 5, 5, 2, 2, 2, 2, 2, 2]),
            dtype=np.float32
        )

        # Action: [T1, u1x, u1y]
        self.action_space = spaces.Box(
            low=np.array([self.system.T1_min, -self.system.a1_max, -self.system.a1_max]),
            high=np.array([self.system.T1_max, self.system.a1_max, self.system.a1_max]),
            dtype=np.float32
        )

        # Episode state
        self.chi = None
        self.t = 0.0
        self.num_triggers = 0
        self.episode_return = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Fixed initial relative state: z = p - e
        # Start with evader ahead at (5, 3), pursuer at origin (0, 0)
        # Relative position: z_pos = p - e = (0,0) - (5,3) = (-5, -3)
        rel_pos = torch.tensor([[-5.0, -3.0]], dtype=torch.float32, device=self.device)
        rel_vel = torch.tensor([[0.6, -0.4]], dtype=torch.float32, device=self.device)
        z0 = torch.cat([rel_pos, rel_vel], dim=1)

        # Random initial clocks (for exploration variety)
        sigma1 = torch.rand(1, device=self.device) * 0.5 + 0.5  # [0.5, 1.0]
        sigma2 = torch.rand(1, device=self.device) * 0.5 + 0.5

        # Initial controls (zero)
        u1 = torch.zeros(1, 2, device=self.device)
        u2 = torch.zeros(1, 2, device=self.device)

        # Augmented state χ = [z, σ₁, σ₂, u1, u2]
        self.chi = torch.cat([z0, sigma1.view(1, 1), sigma2.view(1, 1), u1, u2], dim=1)

        self.t = 0.0
        self.num_triggers = 0
        self.episode_return = 0.0

        obs = self.chi[0].cpu().numpy()
        info = {}

        return obs, info

    def _get_evader_control(self, chi):
        """Compute evader's LQ-Nash control"""
        z = chi[:, 0:4]
        u2 = (1.0 / 2.0) * (self.B2T @ (self.P @ z.T)).T  # r2=2.0

        # Clip to bounds
        norms = torch.norm(u2, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a2_max / norms, max=1.0)
        u2 = u2 * scale

        return u2

    def _get_evader_dwell(self, sigma1: float):
        """Heuristic evader dwell: shorten when pursuer clock is long, lengthen when short."""
        if not self.adaptive_evader:
            return self.evader_T
        sigma1_norm = np.clip(sigma1 / self.system.T1_max, 0.0, 1.0)
        span = self.system.T2_max - self.system.T2_min
        T2 = self.system.T2_min + span * (1.0 - self.evader_aggr * sigma1_norm)
        return float(np.clip(T2, self.system.T2_min, self.system.T2_max))

    def step(self, action):
        """
        Take a step in the environment.
        Note: This is called when pursuer triggers (σ₁ ≤ 0).
        """
        # Parse action
        T1 = float(action[0])
        u1_new = torch.tensor([[action[1], action[2]]], dtype=torch.float32, device=self.device)

        # Clip action to bounds
        T1 = np.clip(T1, self.system.T1_min, self.system.T1_max)
        u1_new = torch.clamp(u1_new, -self.system.a1_max, self.system.a1_max)

        # Update pursuer's state
        self.chi[:, 4] = T1  # Reset σ₁
        self.chi[:, 6:8] = u1_new  # Update u1

        # Immediate trigger cost
        step_reward = -self.trigger_cost
        dwell_span = self.system.T1_max - self.system.T1_min
        step_reward += 0.5 * (T1 - self.system.T1_min) / dwell_span  
        # reward longer dwell Re-train PPO with the higher penalty; the policy will start trading off capture vs.trigger cost.
        self.num_triggers += 1

        # Simulate until next trigger event or termination
        truncated = False
        terminated = False

        while self.t < self.max_time and self.num_triggers < 100:
            sigma1 = self.chi[:, 4]
            sigma2 = self.chi[:, 5]

            # Time to next event
            tau = torch.minimum(sigma1, sigma2).clamp(min=1e-6).item()
            steps = max(1, int(tau / self.dt))
            dt_actual = tau / steps

            # Integrate dynamics (flow phase)
            with torch.no_grad():
                for _ in range(steps):
                    z = self.chi[:, 0:4]
                    u1_curr = self.chi[:, 6:8]
                    u2_curr = self.chi[:, 8:10]

                    # Dynamics
                    z_next = z.clone()
                    z_next[:, 0] = z[:, 0] + dt_actual * z[:, 2]
                    z_next[:, 1] = z[:, 1] + dt_actual * z[:, 3]
                    z_next[:, 2] = z[:, 2] + dt_actual * (u1_curr[:, 0] - u2_curr[:, 0])
                    z_next[:, 3] = z[:, 3] + dt_actual * (u1_curr[:, 1] - u2_curr[:, 1])
                    self.chi[:, 0:4] = z_next

                    # Accumulate running cost (negative reward)
                    cost = running_cost_pursuer(z, u1_curr, Q_pos=1.0, R=0.01).item()
                    step_reward -= dt_actual * cost

                    # Update clocks
                    self.chi[:, 4] -= dt_actual
                    self.chi[:, 5] -= dt_actual

                    self.t += dt_actual

                    # Check termination
                    distance = torch.norm(z_next[:, :2]).item()
                    if distance <= self.catch_tol:
                        terminated = True
                        step_reward += 200.0  # Large bonus for catching
                        break

                    if self.t >= self.max_time:
                        truncated = True
                        step_reward -= 5.0 * distance  # Penalty for final distance
                        break

                if terminated or truncated:
                    break

            # Check for trigger events
            evader_triggers = self.chi[:, 5].item() <= 1e-6
            pursuer_triggers = self.chi[:, 4].item() <= 1e-6

            # Evader triggers (update evader's control)
            if evader_triggers:
                with torch.no_grad():
                    u2_new = self._get_evader_control(self.chi)
                    T2_new = self._get_evader_dwell(self.chi[:, 4].item())
                    self.chi[:, 5] = T2_new  # Reset σ₂ adaptively
                    self.chi[:, 8:10] = u2_new  # Update u2

            # Pursuer triggers - return control to agent
            if pursuer_triggers:
                break  # Agent will provide new action

        # Check if episode should end
        if self.t >= self.max_time:
            truncated = True
        if self.num_triggers >= 100:
            truncated = True

        self.episode_return += step_reward

        obs = self.chi[0].cpu().numpy()
        info = {
            'time': self.t,
            'distance': torch.norm(self.chi[:, :2]).item(),
            'num_triggers': self.num_triggers,
            'episode_return': self.episode_return
        }

        return obs, step_reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass
