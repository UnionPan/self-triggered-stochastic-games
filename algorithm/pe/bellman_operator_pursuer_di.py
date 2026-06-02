import torch
from relative_double_integrator import RelativeDoubleIntegrator, trigger_cost_constant, running_cost_pursuer


class BellmanOperatorPursuerDI:
    """
    Bellman operator for the follower (pursuer) with fixed leader (evader) policy.
    Augmented state χ = [z(4), sigma1, sigma2, u1x, u1y, u2x, u2y] (10D total)
    Leader: Evader with fixed periodic policy (T2, u2) when sigma2=0
    Follower: Pursuer learns policy (T1, u1) when sigma1=0
    """
    def __init__(self, system: RelativeDoubleIntegrator, gamma: float = 0.1, trigger_cost: float = 1.0,
                 Q_pos: float = 1.0, R_control: float = 0.01):
        self.system = system
        self.gamma = gamma
        self.trigger_cost_const = trigger_cost
        self.Q_pos = Q_pos  # Weight on distance (pursuer wants to minimize)
        self.R_control = R_control  # Weight on control effort

    def apply(self, value_fn, chi: torch.Tensor, leader_policy, follower_policy):
        """
        chi: [batch, 10] = [px,py,vx,vy, sigma1, sigma2, u1x, u1y, u2x, u2y]
        leader_policy: Evader policy chi -> (T2,u2) when sigma2=0
        follower_policy: Pursuer policy chi -> (T1,u1) when sigma1=0
        """
        z = chi[:, 0:4]
        sigma1 = chi[:, 4]
        sigma2 = chi[:, 5]
        u1 = chi[:, 6:8]
        u2 = chi[:, 8:10]

        tau = torch.minimum(sigma1, sigma2)
        batch = chi.shape[0]
        updated = torch.zeros(batch, device=chi.device)

        in_flow = (sigma1 > 1e-6) & (sigma2 > 1e-6)
        on_gamma1 = (sigma1 <= 1e-6) & (sigma2 > 1e-6)  # Pursuer (follower) acts
        on_gamma2 = (sigma2 <= 1e-6) & (sigma1 > 1e-6)  # Evader (leader) acts
        on_both = (sigma1 <= 1e-6) & (sigma2 <= 1e-6)

        # Flow: integrate running cost and discounted value
        if in_flow.any():
            idx = in_flow.nonzero(as_tuple=False).squeeze(-1)
            z_flow = z[idx]
            tau_flow = tau[idx]
            u1_flow = u1[idx]
            u2_flow = u2[idx]
            # simple Euler flow with constant controls
            z_next = z_flow.clone()
            z_next[:, 0] = z_flow[:, 0] + tau_flow * z_flow[:, 2]
            z_next[:, 1] = z_flow[:, 1] + tau_flow * z_flow[:, 3]
            z_next[:, 2] = z_flow[:, 2] + tau_flow * (u1_flow[:, 0] - u2_flow[:, 0])
            z_next[:, 3] = z_flow[:, 3] + tau_flow * (u1_flow[:, 1] - u2_flow[:, 1])
            chi_next = torch.zeros_like(chi[idx])
            chi_next[:, 0:4] = z_next
            chi_next[:, 4] = torch.clamp(sigma1[idx] - tau_flow, min=0.0)
            chi_next[:, 5] = torch.clamp(sigma2[idx] - tau_flow, min=0.0)
            chi_next[:, 6:8] = u1_flow
            chi_next[:, 8:10] = u2_flow

            # Pursuer's running cost: wants to minimize distance
            running = running_cost_pursuer(z_flow, u1_flow, Q_pos=self.Q_pos, R=self.R_control)
            cost_integral = tau_flow * running

            # Bellman: cost + discounted future value
            updated[idx] = cost_integral + torch.exp(-self.gamma * tau_flow) * value_fn(chi_next)

        # Pursuer (follower) acts: optimize trigger cost + value
        if on_gamma1.any():
            idx = on_gamma1.nonzero(as_tuple=False).squeeze(-1)
            chi_foll = chi[idx]
            T1_new, u1_new = follower_policy(chi_foll)
            chi_next = chi_foll.clone()
            chi_next[:, 4] = T1_new  # sigma1 reset
            chi_next[:, 6:8] = u1_new  # hold new u1
            # Add trigger cost
            trig = trigger_cost_constant(T1_new, c=self.trigger_cost_const)
            val_next = value_fn(chi_next)
            updated[idx] = trig + val_next

        # Evader (leader) acts: just update state (no optimization)
        if on_gamma2.any():
            idx = on_gamma2.nonzero(as_tuple=False).squeeze(-1)
            chi_lead = chi[idx]
            T2_new, u2_new = leader_policy(chi_lead)
            chi_next = chi_lead.clone()
            chi_next[:, 5] = T2_new  # sigma2 reset
            chi_next[:, 8:10] = u2_new
            updated[idx] = value_fn(chi_next)

        # Both act: evader (leader) then pursuer (follower)
        if on_both.any():
            idx = on_both.nonzero(as_tuple=False).squeeze(-1)
            chi_both = chi[idx]
            # Evader acts first
            T2_new, u2_new = leader_policy(chi_both)
            chi_after_lead = chi_both.clone()
            chi_after_lead[:, 5] = T2_new
            chi_after_lead[:, 8:10] = u2_new
            chi_after_lead[:, 4] = 0.0  # Pursuer acts next
            # Pursuer acts
            T1_new, u1_new = follower_policy(chi_after_lead)
            chi_next = chi_after_lead.clone()
            chi_next[:, 4] = T1_new
            chi_next[:, 6:8] = u1_new
            trig = trigger_cost_constant(T1_new, c=self.trigger_cost_const)
            val_next = value_fn(chi_next)
            updated[idx] = trig + val_next

        return updated
