"""
Train Pursuer as Follower using Vanilla Policy Gradient (REINFORCE)
Leader: Evader with fixed periodic LQ-Nash policy
Follower: Pursuer learns (T1, u1) to minimize distance (maximize negative cost)

Quick smoke test:
    python train_pursuer_pg.py --num_iters 20 --episodes 4 --max_time 2.0 --device cpu
"""

import os
import argparse
import torch
import torch.optim as optim
import numpy as np

from relative_double_integrator import RelativeDoubleIntegrator, running_cost_pursuer
from game_riccati import compute_game_riccati
from follower_networks_di import FollowerPolicyDI


class FixedEvaderLeader:
    """Fixed evader using periodic LQ-Nash control"""
    def __init__(self, system: RelativeDoubleIntegrator, P: torch.Tensor, T2: float):
        self.system = system
        self.P = P
        self.T2 = T2
        self.B2T = torch.tensor([[0, 0, -1, 0],
                                 [0, 0, 0, -1]], dtype=torch.float32, device=P.device)

    def __call__(self, chi: torch.Tensor):
        z = chi[:, 0:4]
        u = (1.0 / 2.0) * (self.B2T @ (self.P @ z.T)).T  # r2=2.0
        norms = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a2_max / norms, max=1.0)
        u = u * scale
        T = torch.full((z.shape[0],), self.T2, device=z.device)
        return T, u


def sample_episode(system, evader_policy, pursuer_policy, device, dt=0.01, max_time=10.0,
                   trigger_cost=5.0, catch_tol=0.3, debug=False):
    """Sample episode and collect states where pursuer acts"""
    # Random initial state
    rel_pos = (torch.rand(1, 2, device=device) - 0.5) * 12.0
    rel_vel = torch.randn(1, 2, device=device) * 0.5
    z0 = torch.cat([rel_pos, rel_vel], dim=1)

    sigma1 = torch.rand(1, device=device) * 0.5 + 0.5
    sigma2 = torch.rand(1, device=device) * 0.5 + 0.5
    u1 = torch.zeros(1, 2, device=device)
    u2 = torch.zeros(1, 2, device=device)
    chi = torch.cat([z0, sigma1.view(1, 1), sigma2.view(1, 1), u1, u2], dim=1).detach()

    # Track states/logprobs where pursuer intervenes
    intervention_states = []
    intervention_actions = []  # list of (T1_sample, u1_sample)

    t = 0.0
    total_cost = torch.tensor(0.0, device=device)
    final_distance = torch.tensor(0.0, device=device)
    caught = False
    num_triggers = 0

    while t < max_time and num_triggers < 100:
        tau = torch.minimum(sigma1, sigma2).clamp(min=1e-6)
        tau_val = tau.detach().item()
        if debug and num_triggers < 3:
            print(f"  t={t:.2f}, tau={tau_val:.3f}, "
                  f"sigma1={sigma1.detach().item():.3f}, sigma2={sigma2.detach().item():.3f}")
        steps = max(1, int(tau_val / dt))
        dt_actual = tau_val / steps

        # Flow (no grad on environment dynamics)
        with torch.no_grad():
            for _ in range(steps):
                z = chi[:, 0:4]
                u1_curr = chi[:, 6:8]
                u2_curr = chi[:, 8:10]

                z_next = z.clone()
                z_next[:, 0] = z[:, 0] + dt_actual * z[:, 2]
                z_next[:, 1] = z[:, 1] + dt_actual * z[:, 3]
                z_next[:, 2] = z[:, 2] + dt_actual * (u1_curr[:, 0] - u2_curr[:, 0])
                z_next[:, 3] = z[:, 3] + dt_actual * (u1_curr[:, 1] - u2_curr[:, 1])
                chi[:, 0:4] = z_next

                cost = running_cost_pursuer(z, u1_curr, Q_pos=1.0, R=0.01)
                total_cost = total_cost + dt_actual * cost

                sigma1 = sigma1 - dt_actual
                sigma2 = sigma2 - dt_actual
                chi[:, 4] = sigma1
                chi[:, 5] = sigma2

                t += dt_actual
                final_distance = torch.norm(z_next[:, :2])

                if final_distance <= catch_tol:
                    caught = True
                    break

        if caught or t >= max_time:
            break

        # Triggers
        evader_act = float(sigma2 <= 1e-6)
        pursuer_act = float(sigma1 <= 1e-6)

        if evader_act:
            with torch.no_grad():
                T2, u2_new = evader_policy(chi)
                sigma2 = T2.view(1)
                u2 = u2_new
                chi[:, 5] = sigma2
                chi[:, 8:10] = u2

        if pursuer_act:
            # Store state for policy gradient
            intervention_states.append(chi.detach().clone())

            # Stochastic action for REINFORCE: sample around policy mean
            T_mu, u_mu = pursuer_policy(chi.detach())
            std_T = 0.1
            std_u = 0.2
            T_dist = torch.distributions.Normal(T_mu, std_T)
            u_dist = torch.distributions.Normal(u_mu, std_u)
            T1 = torch.clamp(T_dist.rsample(), system.T1_min, system.T1_max)
            u1_new = torch.clamp(u_dist.rsample(), -system.a1_max, system.a1_max)

            # Store sampled action for later log-prob computation
            intervention_actions.append((T1.detach(), u1_new.detach()))

            with torch.no_grad():
                sigma1 = T1.view(1)
                u1 = u1_new
                chi[:, 4] = sigma1
                chi[:, 6:8] = u1
                total_cost = total_cost + trigger_cost
                num_triggers += 1

    # Compute return (we want to minimize cost, so return = -cost)
    # Add bonus for catching
    episode_return = -total_cost
    if caught:
        episode_return += 200.0  # Large bonus
    else:
        # Penalty proportional to final distance
        episode_return -= 5.0 * final_distance

    return {
        'intervention_states': intervention_states,
        'intervention_actions': intervention_actions,
        'return': episode_return.detach(),
        'total_cost': total_cost.detach(),
        'final_distance': final_distance.detach(),
        'caught': caught,
        'num_triggers': num_triggers
    }


def main():
    parser = argparse.ArgumentParser(description="Vanilla PG for pursuer follower.")
    parser.add_argument("--num_iters", type=int, default=400, help="Training iterations")
    parser.add_argument("--episodes", type=int, default=16, help="Episodes per iteration")
    parser.add_argument("--max_time", type=float, default=10.0, help="Episode horizon (s)")
    parser.add_argument("--dt", type=float, default=0.01, help="Integration step")
    parser.add_argument("--trigger_cost", type=float, default=5.0, help="Trigger penalty")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    args = parser.parse_args()

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}\n")
    system = RelativeDoubleIntegrator(a1_max=1.4, a2_max=0.7,
                                     T1_bounds=(0.2, 1.0), T2_bounds=(0.5, 2.0))

    # LQ-Nash Riccati solution
    P_np = compute_game_riccati((1.0, 1.0, 0.0), qv=8.0, r1=1.0, r2=2.0)
    P = torch.tensor(P_np, dtype=torch.float32, device=device)

    # Evader = Leader with PERIODIC timing
    evader_leader = FixedEvaderLeader(system, P, T2=1.0)

    # Pursuer = Follower learns SELF-TRIGGERED policy
    pursuer_policy = FollowerPolicyDI(hidden=64, T_min=0.2, T_max=1.0,
                                      a_min=-system.a1_max, a_max=system.a1_max).to(device)

    optimizer = optim.Adam(pursuer_policy.parameters(), lr=5e-4)

    print("="*70)
    print("TRAINING PURSUER WITH VANILLA POLICY GRADIENT (REINFORCE)")
    print("="*70)
    print(f"Leader: Evader with periodic T2=1.0 (LQ-Nash control)")
    print(f"Follower: Pursuer learning (T1, u1) to maximize return\n")

    # Training loop
    num_iterations = args.num_iters
    episodes_per_iter = args.episodes

    for it in range(num_iterations):
        # Sample batch of episodes
        episodes = []
        for ep_idx in range(episodes_per_iter):
            if it == 0 and ep_idx == 0:
                print(f"Sampling first episode...")
            debug = (it == 0 and ep_idx == 0)
            ep = sample_episode(system, evader_leader, pursuer_policy, device,
                                dt=args.dt, max_time=args.max_time, trigger_cost=args.trigger_cost,
                                debug=debug)
            episodes.append(ep)
            if it == 0 and ep_idx == 0:
                print(f"First episode done: return={ep['return'].item():.1f}, caught={ep['caught']}")

        # Compute baseline (mean return)
        returns = torch.tensor([ep['return'] for ep in episodes])
        baseline = returns.mean()

        # Collect all intervention states/actions from all episodes
        all_states = []
        all_actions_T = []
        all_actions_u = []
        all_advantages = []

        for ep in episodes:
            advantage = ep['return'] - baseline.item()
            for state, (act_T, act_u) in zip(ep['intervention_states'], ep['intervention_actions']):
                all_states.append(state)
                all_actions_T.append(act_T)
                all_actions_u.append(act_u)
                all_advantages.append(advantage)

        if len(all_states) == 0:
            continue

        # Stack into batch
        states_batch = torch.cat(all_states, dim=0)
        advantages_batch = torch.tensor(all_advantages, dtype=torch.float32, device=device)
        actions_T = torch.cat(all_actions_T, dim=0).to(device)
        actions_u = torch.cat(all_actions_u, dim=0).to(device)

        # Policy gradient update - REINFORCE with fixed std sampling
        optimizer.zero_grad()

        # Normalize advantages for stability
        advantages_norm = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-6)

        # Recompute log-prob of stored actions under current policy mean
        T_mu, u_mu = pursuer_policy(states_batch)
        std_T = 0.1
        std_u = 0.2
        T_dist = torch.distributions.Normal(T_mu, std_T)
        u_dist = torch.distributions.Normal(u_mu, std_u)
        logprob = T_dist.log_prob(actions_T) + u_dist.log_prob(actions_u).sum(dim=-1)

        loss = -torch.mean(advantages_norm * logprob)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(pursuer_policy.parameters(), 1.0)
        optimizer.step()

        # Logging
        # Verbose log every iteration
        avg_return = returns.mean().item()
        avg_cost = np.mean([ep['total_cost'].detach().cpu().item() for ep in episodes])
        avg_dist = np.mean([ep['final_distance'].detach().cpu().item() for ep in episodes])
        catch_rate = np.mean([float(ep['caught']) for ep in episodes])
        avg_triggers = np.mean([ep['num_triggers'] for ep in episodes])

        with torch.no_grad():
            test_chi = torch.tensor([[-5.0, -3.0, 0.6, -0.4, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0]],
                                   dtype=torch.float32, device=device)
            T1_test, u1_test = pursuer_policy(test_chi)
            u1_norm = torch.norm(u1_test).item()

        print(f"Iter {it:3d}: return={avg_return:7.1f}, cost={avg_cost:6.1f}, "
              f"dist={avg_dist:5.2f}, catch={catch_rate:.2f}, trigs={avg_triggers:.1f}, "
              f"||u1||={u1_norm:.2f}, T1={T1_test.item():.3f}", flush=True)

    # Save
    os.makedirs("pursuit_results", exist_ok=True)
    torch.save(pursuer_policy.state_dict(), "pursuit_results/pursuer_policy_stackelberg.pt")
    print("\n✓ Saved policy gradient pursuer")


if __name__ == "__main__":
    main()
