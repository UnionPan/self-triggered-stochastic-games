import numpy as np
import torch


class RelativeDoubleIntegrator:
    """
    Relative dynamics between pursuer (1) and evader (2):
      z = [px, py, vx, vy] = p - e
      z_dot = A z + B1 u1 + B2 u2
      A = [[0,0,1,0],[0,0,0,1],[0,0,0,0],[0,0,0,0]]
      B1 = [[0,0],[0,0],[1,0],[0,1]]
      B2 = [[0,0],[0,0],[-1,0],[0,-1]]
    Controls u1,u2 are accelerations held between triggers.
    """
    def __init__(self,
                 a1_max: float = 1.0,
                 a2_max: float = 1.0,
                 T1_bounds=(0.5, 2.0),
                 T2_bounds=(0.5, 2.0)):
        self.a1_max = a1_max
        self.a2_max = a2_max
        self.T1_min, self.T1_max = T1_bounds
        self.T2_min, self.T2_max = T2_bounds

    def clip_control(self, u: torch.Tensor, is_leader: bool) -> torch.Tensor:
        vmax = self.a1_max if is_leader else self.a2_max
        norm = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(vmax / norm, max=1.0)
        return u * scale

    def flow(self, state: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor, dt: float) -> torch.Tensor:
        """
        state: [..., 4] = [px, py, vx, vy] relative
        u1,u2: [..., 2]
        """
        px = state[..., 0] + dt * state[..., 2]
        py = state[..., 1] + dt * state[..., 3]
        vx = state[..., 2] + dt * (u1[..., 0] - u2[..., 0])
        vy = state[..., 3] + dt * (u1[..., 1] - u2[..., 1])
        return torch.stack([px, py, vx, vy], dim=-1)


def trigger_cost_constant(T: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return c * torch.ones_like(T)


def running_cost_evader(z: torch.Tensor, u2: torch.Tensor, Q_pos: float = 1.0, R: float = 0.01) -> torch.Tensor:
    """
    Evader's instantaneous running cost.
    Wants to MAXIMIZE distance from pursuer → MINIMIZE negative distance.

    Args:
        z: [..., 4] relative state [px-ex, py-ey, vx, vy]
        u2: [..., 2] evader control
        Q_pos: weight on position (distance penalty)
        R: weight on control effort

    Returns:
        cost: [...] scalar running cost per unit time
    """
    # Evader wants to be FAR from pursuer → penalize small distance
    # Cost = -Q * ||position||^2 + R * ||control||^2
    pos_penalty = -Q_pos * torch.sum(z[..., :2]**2, dim=-1)
    control_penalty = R * torch.sum(u2**2, dim=-1)
    return pos_penalty + control_penalty


def running_cost_pursuer(z: torch.Tensor, u1: torch.Tensor, Q_pos: float = 1.0, R: float = 0.01) -> torch.Tensor:
    """
    Pursuer's instantaneous running cost.
    Wants to MINIMIZE distance to evader → MINIMIZE positive distance.

    Args:
        z: [..., 4] relative state [px-ex, py-ey, vx, vy]
        u1: [..., 2] pursuer control
        Q_pos: weight on position (capture reward)
        R: weight on control effort

    Returns:
        cost: [...] scalar running cost per unit time
    """
    # Pursuer wants to be CLOSE to evader → penalize large distance
    # Cost = +Q * ||position||^2 + R * ||control||^2
    pos_penalty = Q_pos * torch.sum(z[..., :2]**2, dim=-1)
    control_penalty = R * torch.sum(u1**2, dim=-1)
    return pos_penalty + control_penalty
