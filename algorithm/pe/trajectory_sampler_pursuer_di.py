import torch
from dataclasses import dataclass

from relative_double_integrator import RelativeDoubleIntegrator


@dataclass
class TrajectoryBatchPursuerDI:
    flow_states: torch.Tensor
    intervention_states: torch.Tensor
    intervention_times: torch.Tensor


class OnPolicySamplerPursuerDI:
    def __init__(self, system: RelativeDoubleIntegrator, dt: float = 0.01):
        self.system = system
        self.dt = dt

    @torch.no_grad()
    def sample(self, leader_policy, follower_policy, num_traj: int = 16, max_time: float = 3.0, max_events: int = 30, device='cpu'):
        flow_list = []
        interv_list = []
        interv_times = []
        for _ in range(num_traj):
            # init relative state with meaningful separation
            # Position: sample from larger range including test states
            rel_pos = (torch.rand(1, 2, device=device) - 0.5) * 12.0  # Range [-6, 6] for px, py
            # Velocity: small random velocities
            rel_vel = torch.randn(1, 2, device=device) * 0.5
            z = torch.cat([rel_pos, rel_vel], dim=1)  # [1, 4]

            sigma1 = torch.rand(1, device=device) * (self.system.T1_max - self.system.T1_min) + self.system.T1_min
            sigma2 = torch.rand(1, device=device) * (self.system.T2_max - self.system.T2_min) + self.system.T2_min
            u1 = torch.zeros(1, 2, device=device)
            u2 = torch.zeros(1, 2, device=device)
            chi = torch.cat([z, sigma1.view(1,1), sigma2.view(1,1), u1, u2], dim=1)  # [1,10]
            t = 0.0
            events = 0
            while t < max_time and events < max_events:
                tau = torch.minimum(sigma1, sigma2).item()
                steps = max(1, int(tau / self.dt))
                dt_actual = tau / steps
                for _ in range(steps):
                    # flow step with held u1,u2
                    z = chi[:, 0:4]
                    u1_curr = chi[:, 6:8]
                    u2_curr = chi[:, 8:10]
                    z_next = z.clone()
                    z_next[:, 0] = z[:, 0] + dt_actual * z[:, 2]
                    z_next[:, 1] = z[:, 1] + dt_actual * z[:, 3]
                    z_next[:, 2] = z[:, 2] + dt_actual * (u1_curr[:, 0] - u2_curr[:, 0])
                    z_next[:, 3] = z[:, 3] + dt_actual * (u1_curr[:, 1] - u2_curr[:, 1])
                    chi[:, 0:4] = z_next
                    flow_list.append(chi.clone())
                    sigma1 = sigma1 - dt_actual
                    sigma2 = sigma2 - dt_actual
                    chi[:, 4] = sigma1
                    chi[:, 5] = sigma2
                    t += dt_actual
                    if t >= max_time:
                        break
                # boundary - REVERSED ROLES
                # sigma1=0: Pursuer (follower) acts
                # sigma2=0: Evader (leader) acts
                pursuer_act = sigma1.item() <= 1e-6
                evader_act = sigma2.item() <= 1e-6

                if evader_act:
                    # Evader (leader) acts - just update state
                    T2, u2_new = leader_policy(chi)
                    sigma2 = T2.view(1)
                    u2 = u2_new
                    chi[:, 5] = sigma2
                    chi[:, 8:10] = u2
                    events += 1

                if pursuer_act:
                    # Pursuer (follower) acts - INTERVENTION
                    interv_list.append(chi.clone())
                    interv_times.append(torch.tensor(t, device=device))
                    T1, u1_new = follower_policy(chi)
                    sigma1 = T1.view(1)
                    u1 = u1_new
                    chi[:, 4] = sigma1
                    chi[:, 6:8] = u1
                    events += 1
            # end trajectory
        flow_states = torch.cat(flow_list, dim=0) if flow_list else torch.empty(0,10,device=device)
        intervention_states = torch.cat(interv_list, dim=0) if interv_list else torch.empty(0,10,device=device)
        intervention_times = torch.stack(interv_times) if interv_times else torch.empty(0,device=device)
        return TrajectoryBatchPursuerDI(flow_states, intervention_states, intervention_times)
