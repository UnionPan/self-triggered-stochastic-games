"""
Train Pursuer as Follower (learns self-triggered timing to catch evader)
Leader: Evader with fixed periodic LQ-Nash policy
Follower: Pursuer learns (T1, u1) to minimize distance

CLI flags allow shorter smoke tests when debugging:
    python train_pursuer_follower.py --num_iters 20 --max_time 1.5
"""

import os
import argparse
import torch
import torch.optim as optim

from relative_double_integrator import RelativeDoubleIntegrator, running_cost_pursuer
from game_riccati import compute_game_riccati
from follower_networks_di import FollowerPolicyDI, FollowerValueDI
from bellman_operator_pursuer_di import BellmanOperatorPursuerDI
from trajectory_sampler_pursuer_di import OnPolicySamplerPursuerDI


class FixedEvaderLeader:
    """Fixed evader using periodic LQ-Nash control"""
    def __init__(self, system: RelativeDoubleIntegrator, P: torch.Tensor, T2: float):
        self.system = system
        self.P = P
        self.T2 = T2
        # For evader: u2 = +1/r2 * B2^T * P * z, where B2^T extracts velocity components
        # B2 = [[0,0],[0,0],[-1,0],[0,-1]], so B2^T = [[0,0,-1,0],[0,0,0,-1]]
        self.B2T = torch.tensor([[0, 0, -1, 0],
                                 [0, 0, 0, -1]], dtype=torch.float32, device=P.device)

    def __call__(self, chi: torch.Tensor):
        z = chi[:, 0:4]
        # Evader control (maximizes distance): u2 = +1/r2 * B2^T * P * z
        u = (1.0 / 2.0) * (self.B2T @ (self.P @ z.T)).T  # r2=2.0, shape [batch, 2]
        norms = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a2_max / norms, max=1.0)
        u = u * scale
        T = torch.full((z.shape[0],), self.T2, device=z.device)
        return T, u


def parse_args():
    parser = argparse.ArgumentParser(description="Train pursuer as self-triggered follower.")
    parser.add_argument("--num_iters", type=int, default=500, help="Training iterations (outer loop).")
    parser.add_argument("--num_traj", type=int, default=8, help="Trajectories per batch.")
    parser.add_argument("--max_time", type=float, default=3.0, help="Sim horizon per sampled trajectory (s).")
    parser.add_argument("--dt", type=float, default=0.01, help="Integration step.")
    parser.add_argument("--trigger_cost", type=float, default=1.0, help="Pursuer trigger penalty.")
    parser.add_argument("--gamma", type=float, default=0.1, help="Discount rate.")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda).")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    system = RelativeDoubleIntegrator(a1_max=1.0, a2_max=0.8,
                                     T1_bounds=(0.5, 2.0), T2_bounds=(0.5, 2.0))

    # LQ-Nash Riccati solution
    P_np = compute_game_riccati((1.0, 1.0, 0.0), qv=8.0, r1=1.0, r2=2.0)
    P = torch.tensor(P_np, dtype=torch.float32, device=device)

    # Evader = Leader with PERIODIC timing (T2=1.0 constant)
    evader_leader = FixedEvaderLeader(system, P, T2=1.0)

    # Pursuer = Follower learns SELF-TRIGGERED policy
    pursuer_policy = FollowerPolicyDI(hidden=64, T_min=0.5, T_max=2.0,
                                      a_min=-system.a1_max, a_max=system.a1_max).to(device)
    pursuer_value = FollowerValueDI(hidden=64).to(device)

    bellman = BellmanOperatorPursuerDI(system, gamma=args.gamma, trigger_cost=args.trigger_cost,
                                       Q_pos=1.0, R_control=0.01)
    sampler = OnPolicySamplerPursuerDI(system, dt=args.dt)

    opt_pi = optim.Adam(pursuer_policy.parameters(), lr=3e-4)
    opt_v = optim.Adam(pursuer_value.parameters(), lr=3e-4)

    print("="*70)
    print("TRAINING PURSUER (FOLLOWER) WITH SELF-TRIGGERED TIMING")
    print("="*70)
    print(f"Leader: Evader with periodic T2=1.0 (LQ-Nash control)")
    print(f"Follower: Pursuer learning (T1, u1) to minimize distance")
    print(f"Device: {device}, iterations: {args.num_iters}, trajectories/batch: {args.num_traj}, "
          f"max_time: {args.max_time}s, trigger_cost: {args.trigger_cost}\n")

    for it in range(args.num_iters):
        batch = sampler.sample(evader_leader, pursuer_policy, num_traj=args.num_traj,
                               max_time=args.max_time, device=device)
        if batch.flow_states.shape[0] == 0 or batch.intervention_states.shape[0] == 0:
            continue

        # Critic update
        chi_critic = torch.cat([batch.flow_states, batch.intervention_states], dim=0)
        target = bellman.apply(lambda x: pursuer_value(x), chi_critic, evader_leader, pursuer_policy)
        pred = pursuer_value(chi_critic)
        loss_v = torch.mean((pred - target.detach())**2)
        opt_v.zero_grad()
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(pursuer_value.parameters(), 1.0)
        opt_v.step()

        # Actor update
        chi_actor = batch.intervention_states
        T1, u1 = pursuer_policy(chi_actor)
        chi_next = chi_actor.clone()
        chi_next[:, 4] = T1          # Update sigma1
        chi_next[:, 6:8] = u1        # Update u1
        trig = torch.full_like(T1, 1.0)
        val = pursuer_value(chi_next)
        loss_pi = torch.mean(trig + val)

        opt_pi.zero_grad()
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(pursuer_policy.parameters(), 1.0)
        opt_pi.step()

        # Verbose every iteration
        with torch.no_grad():
            test_chi = torch.tensor([[5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
                                   dtype=torch.float32, device=device)
            T1_test, u1_test = pursuer_policy(test_chi)
            u1_norm = torch.norm(u1_test).item()

            # Nash baseline
            z = test_chi[:, 0:4]
            # Pursuer control: u1 = -1/r1 * B1^T * P * z, where B1^T extracts velocity components
            B1T = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float32, device=device)
            u_nash = -(1.0 / 1.0) * (B1T @ (P @ z.T)).T  # r1=1.0
            u_nash_norm = torch.norm(u_nash).item()

        print(f"Iter {it:3d}: loss_v={loss_v.item():.3f}, loss_pi={loss_pi.item():.3f}, "
              f"||u1||={u1_norm:.2f} (Nash: {u_nash_norm:.2f}), T1={T1_test.item():.3f}",
              flush=True)

    # Save
    os.makedirs("pursuit_results", exist_ok=True)
    torch.save(pursuer_policy.state_dict(), "pursuit_results/pursuer_policy_stackelberg.pt")
    torch.save(pursuer_value.state_dict(), "pursuit_results/pursuer_value_stackelberg.pt")
    print("\n✓ Saved Stackelberg pursuer (self-triggered)")


if __name__ == "__main__":
    main()
