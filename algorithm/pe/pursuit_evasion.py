"""
2D Single-Integrator Pursuit–Evasion with Self-Triggered Timing
----------------------------------------------------------------
Minimal scaffold to exercise the timing framework on a richer state
than the scalar buffer. This focuses on simulation with simple
policies; you can plug in learned networks in place of the heuristics.
"""

import math
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.linalg as la
from game_riccati import compute_game_riccati


@dataclass
class PEState:
    px: float
    py: float
    vx1: float
    vy1: float
    ex: float
    ey: float
    vx2: float
    vy2: float
    sigma1: float
    sigma2: float
    a1x: float
    a1y: float
    a2x: float
    a2y: float

    def as_array(self) -> np.ndarray:
        return np.array([self.px, self.py, self.vx1, self.vy1, self.ex, self.ey, self.vx2, self.vy2])


class DoubleIntegratorSystem:
    def __init__(self,
                 a1_max: float = 1.0,
                 a2_max: float = 1.0,
                 T1_bounds: Tuple[float, float] = (0.1, 5.0),
                 T2_bounds: Tuple[float, float] = (0.1, 5.0)):
        self.a1_max = a1_max
        self.a2_max = a2_max
        self.T1_min, self.T1_max = T1_bounds
        self.T2_min, self.T2_max = T2_bounds

    def step(self, state: PEState, dt: float) -> PEState:
        # simple semi-implicit integration
        vx1 = state.vx1 + dt * state.a1x
        vy1 = state.vy1 + dt * state.a1y
        vx2 = state.vx2 + dt * state.a2x
        vy2 = state.vy2 + dt * state.a2y
        px = state.px + dt * vx1
        py = state.py + dt * vy1
        ex = state.ex + dt * vx2
        ey = state.ey + dt * vy2
        sigma1 = max(0.0, state.sigma1 - dt)
        sigma2 = max(0.0, state.sigma2 - dt)
        return PEState(px, py, vx1, vy1, ex, ey, vx2, vy2, sigma1, sigma2, state.a1x, state.a1y, state.a2x, state.a2y)

    def clip_control(self, a: Tuple[float, float], is_leader: bool) -> Tuple[float, float]:
        amax = self.a1_max if is_leader else self.a2_max
        norm = math.hypot(a[0], a[1])
        if norm > amax + 1e-9:
            scale = amax / norm
            return a[0] * scale, a[1] * scale
        return a

    def clip_dwell(self, T: float, is_leader: bool) -> float:
        if is_leader:
            return float(np.clip(T, self.T1_min, self.T1_max))
        return float(np.clip(T, self.T2_min, self.T2_max))


class HeuristicLeader:
    """
    Pursuer: choose control toward evader, modest dwell.
    Input: state tensor [..., 4] = (px, py, ex, ey)
    """
    def __init__(self, system, T: float = 1.0):
        self.system = system
        self.T = T

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # state shape [..., 4]
        rel = relative_position(state)
        norm = torch.norm(rel, dim=-1, keepdim=True).clamp(min=1e-6)
        dir_vec = rel / norm
        u = dir_vec * self.system.v1_max
        T = torch.full_like(norm, self.T)
        return T.squeeze(-1), u.squeeze(-2)


class HeuristicFollower:
    """
    Evader: choose control away from pursuer, longer dwell.
    """
    def __init__(self, system, T: float = 1.5):
        self.system = system
        self.T = T

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rel = relative_position(state)
        norm = torch.norm(rel, dim=-1, keepdim=True).clamp(min=1e-6)
        dir_vec = rel / norm
        u = -dir_vec * self.system.v2_max
        T = torch.full_like(norm, self.T)
        return T.squeeze(-1), u.squeeze(-2)


class NashLeader:
    """
    Pursuer best-response for the simple distance game (no timing cost):
    move directly toward the evader at max speed, update as often as allowed.
    """
    def __init__(self, system, dwell: float = None):
        self.system = system
        self.dwell = dwell if dwell is not None else system.T1_min

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rel = relative_position(state)
        norm = torch.norm(rel, dim=-1, keepdim=True).clamp(min=1e-6)
        dir_vec = rel / norm
        u = dir_vec * (self.system.a1_max if hasattr(self.system, "a1_max") else self.system.v1_max)
        T = torch.full_like(norm, self.dwell)
        return T.squeeze(-1), u.squeeze(-2)


class NashFollower:
    """
    Evader best-response for the simple distance game (no timing cost):
    move directly away from pursuer at max speed, update as often as allowed.
    """
    def __init__(self, system, dwell: float = None):
        self.system = system
        self.dwell = dwell if dwell is not None else system.T2_min

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rel = relative_position(state)
        norm = torch.norm(rel, dim=-1, keepdim=True).clamp(min=1e-6)
        dir_vec = rel / norm
        u = -dir_vec * (self.system.a2_max if hasattr(self.system, "a2_max") else self.system.v2_max)
        T = torch.full_like(norm, self.dwell)
        return T.squeeze(-1), u.squeeze(-2)


def relative_position(state: torch.Tensor) -> torch.Tensor:
    """Extract pursuer minus evader position from state tensor."""
    if state.shape[-1] >= 6:  # double integrator layout [px, py, vx1, vy1, ex, ey, vx2, vy2]
        return state[..., 0:2] - state[..., 4:6]
    else:  # single integrator layout [px, py, ex, ey]
        return state[..., 0:2] - state[..., 2:4]


def relative_state(state: torch.Tensor) -> torch.Tensor:
    """Return full relative state [px-ex, py-ey, vx1-vx2, vy1-vy2]."""
    if state.shape[-1] >= 8:
        pos = state[..., 0:2] - state[..., 4:6]
        vel = state[..., 2:4] - state[..., 6:8]
        return torch.cat([pos, vel], dim=-1)
    else:
        pos = state[..., 0:2] - state[..., 2:4]
        vel = torch.zeros_like(pos)
        return torch.cat([pos, vel], dim=-1)


class LQZeroSumLeader:
    """
    Closed-form Isaacs solution for z_dot = u1 - u2 with anisotropic/coupled Q.
    J = ∫ (z^T Q z + r1 ||u1||^2 - r2 ||u2||^2) dt.
    Isaacs condition holds for r2 > r1; P solves Q - P^2*(1/r1 - 1/r2) = 0 => P = sqrtm(Q/coef).
    Controls: u1* = -R1^{-1} P z, u2* = +R2^{-1} P z, clipped to bounds.
    """
    def __init__(self, system, q: Tuple[float, float, float] = (1.0, 0.5, 0.3), r1: float = 1.0, r2: float = 2.0, dwell: float = None, qv: float = 0.1):
        assert r2 > r1, "Require r2 > r1 for positive-definite Isaacs solution."
        self.system = system
        self.r1 = r1
        self.r2 = r2
        self.dwell = dwell if dwell is not None else system.T1_min
        self.P = compute_game_riccati(q, qv, r1, r2)

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = relative_state(state)
        z_np = z.detach().cpu().numpy()
        u = - (1.0 / self.r1) * (self.P @ z_np.T).T
        norms = np.linalg.norm(u, axis=-1, keepdims=True)
        vmax = self.system.a1_max if hasattr(self.system, "a1_max") else self.system.v1_max
        clip = np.where(norms > vmax, vmax / (norms + 1e-9), 1.0)
        u = u * clip
        T = torch.full((z.shape[0],), self.dwell, dtype=torch.float32)
        return T, torch.tensor(u, dtype=torch.float32)


class LQZeroSumFollower:
    def __init__(self, system, q: Tuple[float, float, float] = (1.0, 0.5, 0.3), r1: float = 1.0, r2: float = 2.0, dwell: float = None, qv: float = 0.1):
        assert r2 > r1, "Require r2 > r1 for positive-definite Isaacs solution."
        self.system = system
        self.r1 = r1
        self.r2 = r2
        self.dwell = dwell if dwell is not None else system.T2_min
        self.P = compute_game_riccati(q, qv, r1, r2)

    def __call__(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = relative_state(state)
        z_np = z.detach().cpu().numpy()
        u = + (1.0 / self.r2) * (self.P @ z_np.T).T
        norms = np.linalg.norm(u, axis=-1, keepdims=True)
        vmax = self.system.a2_max if hasattr(self.system, "a2_max") else self.system.v2_max
        clip = np.where(norms > vmax, vmax / (norms + 1e-9), 1.0)
        u = u * clip
        T = torch.full((z.shape[0],), self.dwell, dtype=torch.float32)
        return T, torch.tensor(u, dtype=torch.float32)


def simulate_episode(system,
                     leader_policy: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
                     follower_policy: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
                     x0: Tuple[float, float, float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0),
                     T_horizon: float = 20.0,
                     dt: float = 0.01,
                     max_triggers: int = 200) -> Dict:
    state = PEState(*x0, sigma1=0.0, sigma2=0.0, a1x=0.0, a1y=0.0, a2x=0.0, a2y=0.0)

    times = [0.0]
    traj = [state.as_array()]
    trigger_times_1, trigger_times_2 = [0.0], [0.0]
    T1_list, T2_list = [], []

    t = 0.0
    num_trig = 0
    while t < T_horizon and num_trig < max_triggers:
        # Leader acts if sigma1 <= 0
        if state.sigma1 <= 1e-6:
            # Pass full 8D state including velocities
            obs = torch.tensor([[state.px, state.py, state.vx1, state.vy1,
                                state.ex, state.ey, state.vx2, state.vy2]], dtype=torch.float32)
            T1, u1 = leader_policy(obs)
            u1_np = u1.detach().cpu().numpy().reshape(-1)
            a1x, a1y = system.clip_control((u1_np[0], u1_np[1]), True)
            T1 = system.clip_dwell(float(T1.view(-1)[0].item()), True)
            state.sigma1 = T1
            state.a1x, state.a1y = a1x, a1y  # Set accelerations, not velocities!
            T1_list.append(T1)
            trigger_times_1.append(t)
            num_trig += 1

        # Follower acts if sigma2 <= 0
        if state.sigma2 <= 1e-6:
            # Pass full 8D state including velocities
            obs = torch.tensor([[state.px, state.py, state.vx1, state.vy1,
                                state.ex, state.ey, state.vx2, state.vy2]], dtype=torch.float32)
            T2, u2 = follower_policy(obs)
            u2_np = u2.detach().cpu().numpy().reshape(-1)
            a2x, a2y = system.clip_control((u2_np[0], u2_np[1]), False)
            T2 = system.clip_dwell(float(T2.view(-1)[0].item()), False)
            state.sigma2 = T2
            state.a2x, state.a2y = a2x, a2y  # Set accelerations, not velocities!
            T2_list.append(T2)
            trigger_times_2.append(t)
            num_trig += 1

        # advance to next trigger
        tau = min(state.sigma1, state.sigma2, T_horizon - t)
        steps = max(1, int(tau / dt))
        dt_actual = tau / steps
        for _ in range(steps):
            state = system.step(state, dt_actual)
            t += dt_actual
            times.append(t)
            traj.append(state.as_array())
            if t >= T_horizon:
                break

    return {
        "times": np.array(times),
        "states": np.vstack(traj),
        "trigger_times_1": np.array(trigger_times_1),
        "trigger_times_2": np.array(trigger_times_2),
        "T1_list": np.array(T1_list),
        "T2_list": np.array(T2_list),
    }


def distance(traj: Dict) -> np.ndarray:
    states = traj["states"]
    if states.shape[1] >= 6:  # double integrator layout [px, py, vx1, vy1, ex, ey, vx2, vy2]
        pxy = states[:, 0:2]
        exy = states[:, 4:6]
    else:  # single integrator layout [px, py, ex, ey]
        pxy = states[:, 0:2]
        exy = states[:, 2:4]
    rel = pxy - exy
    return np.linalg.norm(rel, axis=1)


def plot_trajectory(traj: Dict, save_path: str = None):
    """Render 2D paths and distance over time."""
    times = traj["times"]
    states = traj["states"]
    if states.shape[1] >= 6:
        pxy = states[:, 0:2]
        exy = states[:, 4:6]
    else:
        pxy = states[:, 0:2]
        exy = states[:, 2:4]
    dist = distance(traj)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 2D path
    ax = axes[0]
    ax.plot(pxy[:, 0], pxy[:, 1], 'b-', label='Pursuer')
    ax.plot(exy[:, 0], exy[:, 1], 'r-', label='Evader')
    ax.scatter(pxy[0, 0], pxy[0, 1], c='b', marker='o', label='Start P')
    ax.scatter(exy[0, 0], exy[0, 1], c='r', marker='o', label='Start E')
    ax.scatter(pxy[-1, 0], pxy[-1, 1], c='b', marker='x', label='End P')
    ax.scatter(exy[-1, 0], exy[-1, 1], c='r', marker='x', label='End E')
    # mark trigger points along trajectories
    for t in traj["trigger_times_1"]:
        idx = np.searchsorted(traj["times"], t)
        idx = min(idx, len(pxy)-1)
        ax.scatter(pxy[idx, 0], pxy[idx, 1], c='b', marker='.', alpha=0.5)
    for t in traj["trigger_times_2"]:
        idx = np.searchsorted(traj["times"], t)
        idx = min(idx, len(exy)-1)
        ax.scatter(exy[idx, 0], exy[idx, 1], c='r', marker='.', alpha=0.5)
    ax.set_title("Trajectories")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    # pad axes to show the path clearly
    all_xy = np.vstack([pxy, exy])
    x_min, y_min = all_xy.min(axis=0)
    x_max, y_max = all_xy.max(axis=0)
    pad_x = 0.1 * max(1e-3, x_max - x_min)
    pad_y = 0.1 * max(1e-3, y_max - y_min)
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(y_min - pad_y, y_max + pad_y)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Distance over time with triggers
    ax = axes[1]
    ax.plot(times, dist, 'k-', label='‖p-e‖')
    for t in traj["trigger_times_1"]:
        ax.axvline(t, color='blue', alpha=0.2, linewidth=1)
    for t in traj["trigger_times_2"]:
        ax.axvline(t, color='red', alpha=0.2, linewidth=1)
    ax.set_title("Distance vs Time")
    ax.set_xlabel("t")
    ax.set_ylabel("distance")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved trajectory plot to {save_path}")
    return fig


if __name__ == "__main__":
    # Moderate authority, symmetric dwell
    system = DoubleIntegratorSystem(a1_max=1.0, a2_max=0.8, T1_bounds=(0.5, 1.5), T2_bounds=(0.5, 1.5))

    leader = LQZeroSumLeader(system, q=(1, 0.3, 0), r1=1.0, r2=1.2, qv=0)
    follower = LQZeroSumFollower(system, q=(1.0, 0.2, 0.0), r1=1.0, r2=2.0, qv=0)

    # Initial positions more aligned + small velocities for gentle curves
    traj = simulate_episode(
        system,
        leader,
        follower,
        x0=(0.0, 0.0, 0.15, 0.1, 6.0, 1.0, -0.1, 0.05),  # Less lateral offset (1.0 vs 2.0)
        T_horizon=20.0
    )
    d = distance(traj)
    print(f"Final separation: {d[-1]:.2f}")
    print(f"Leader triggers: {len(traj['trigger_times_1'])}, Follower triggers: {len(traj['trigger_times_2'])}")
    print(f"Avg T1: {np.mean(traj['T1_list']):.2f}, Avg T2: {np.mean(traj['T2_list']):.2f}")
    plot_trajectory(traj, save_path="pursuit_evasion_demo.png")
