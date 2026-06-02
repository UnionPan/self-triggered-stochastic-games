"""
Train Pursuer as Follower using PPO (Proximal Policy Optimization)
Leader: Evader with fixed periodic LQ-Nash policy
Follower: Pursuer learns (T1, u1) to minimize distance
"""

import os
import argparse
import torch
import torch.optim as optim
import numpy as np
from collections import deque

from relative_double_integrator import RelativeDoubleIntegrator, running_cost_pursuer
from game_riccati import compute_game_riccati
from follower_networks_di import FollowerPolicyDI, FollowerValueDI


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


class RolloutBuffer:
    """Store trajectories for PPO updates"""
    def __init__(self):
        self.states = []
        self.actions_T = []
        self.actions_u = []
        self.logprobs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def clear(self):
        self.states.clear()
        self.actions_T.clear()
        self.actions_u.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def add(self, state, action_T, action_u, logprob, reward, value, done):
        self.states.append(state)
        self.actions_T.append(action_T)
        self.actions_u.append(action_u)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)


def sample_episode(system, evader_policy, pursuer_policy, value_net, buffer, device,
                   dt=0.01, max_time=10.0, trigger_cost=3.0, catch_tol=0.3,
                   std_T=0.15, std_u=0.25):
    """Sample episode and store in buffer"""
    # Random initial state
    rel_pos = (torch.rand(1, 2, device=device) - 0.5) * 12.0
    rel_vel = torch.randn(1, 2, device=device) * 0.5
    z0 = torch.cat([rel_pos, rel_vel], dim=1)

    sigma1 = torch.rand(1, device=device) * 0.5 + 0.5
    sigma2 = torch.rand(1, device=device) * 0.5 + 0.5
    u1 = torch.zeros(1, 2, device=device)
    u2 = torch.zeros(1, 2, device=device)
    chi = torch.cat([z0, sigma1.view(1, 1), sigma2.view(1, 1), u1, u2], dim=1).detach()

    t = 0.0
    total_cost = 0.0
    final_distance = 0.0
    caught = False
    num_triggers = 0

    while t < max_time and num_triggers < 100:
        tau = torch.minimum(sigma1, sigma2).clamp(min=1e-6).item()
        steps = max(1, int(tau / dt))
        dt_actual = tau / steps

        # Flow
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

                cost = running_cost_pursuer(z, u1_curr, Q_pos=1.0, R=0.01).item()
                total_cost += dt_actual * cost

                sigma1 = sigma1 - dt_actual
                sigma2 = sigma2 - dt_actual
                chi[:, 4] = sigma1
                chi[:, 5] = sigma2

                t += dt_actual
                final_distance = torch.norm(z_next[:, :2]).item()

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
            # Store state and get value
            state = chi.detach().clone()
            with torch.no_grad():
                value = value_net(state).item()

            # Sample action from policy
            T_mu, u_mu = pursuer_policy(state)
            T_dist = torch.distributions.Normal(T_mu, std_T)
            u_dist = torch.distributions.Normal(u_mu, std_u)
            T_sample = torch.clamp(T_dist.rsample(), system.T1_min, system.T1_max)
            u_sample = torch.clamp(u_dist.rsample(), -system.a1_max, system.a1_max)

            # Compute log probability
            logprob = T_dist.log_prob(T_sample) + u_dist.log_prob(u_sample).sum(dim=-1)

            # Step reward: negative running cost during this step
            step_reward = -trigger_cost  # Immediate trigger cost

            # Add to buffer
            buffer.add(state, T_sample.detach(), u_sample.detach(),
                      logprob.detach(), step_reward, value, False)

            # Apply action
            with torch.no_grad():
                sigma1 = T_sample.view(1)
                u1 = u_sample
                chi[:, 4] = sigma1
                chi[:, 6:8] = u1
                total_cost += trigger_cost
                num_triggers += 1

    # Terminal reward
    episode_return = -total_cost
    if caught:
        episode_return += 200.0
    else:
        episode_return -= 5.0 * final_distance

    # Mark last step as done
    if len(buffer.rewards) > 0:
        buffer.dones[-1] = True
        buffer.rewards[-1] += episode_return  # Add terminal reward to last step

    return {
        'return': episode_return,
        'total_cost': total_cost,
        'final_distance': final_distance,
        'caught': caught,
        'num_triggers': num_triggers
    }


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    """Compute Generalized Advantage Estimation"""
    advantages = []
    gae = 0

    for i in reversed(range(len(rewards))):
        if dones[i]:
            next_value = 0
            gae = 0
        else:
            next_value = values[i + 1] if i + 1 < len(values) else 0

        delta = rewards[i] + gamma * next_value - values[i]
        gae = delta + gamma * gae_lambda * gae
        advantages.insert(0, gae)

    returns = [adv + val for adv, val in zip(advantages, values)]
    return advantages, returns


def ppo_update(policy_net, value_net, opt_policy, opt_value, buffer,
               epochs=10, batch_size=64, clip_eps=0.2, std_T=0.15, std_u=0.25):
    """PPO update step"""
    # Convert buffer to tensors
    states = torch.cat(buffer.states, dim=0)
    actions_T = torch.cat(buffer.actions_T, dim=0)
    actions_u = torch.cat(buffer.actions_u, dim=0)
    old_logprobs = torch.cat(buffer.logprobs, dim=0)

    # Compute advantages using GAE
    advantages, returns = compute_gae(buffer.rewards, buffer.values, buffer.dones)
    advantages = torch.tensor(advantages, dtype=torch.float32, device=states.device)
    returns = torch.tensor(returns, dtype=torch.float32, device=states.device)

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO epochs
    for _ in range(epochs):
        # Create random minibatches
        indices = torch.randperm(states.shape[0])

        for start in range(0, states.shape[0], batch_size):
            end = min(start + batch_size, states.shape[0])
            idx = indices[start:end]

            batch_states = states[idx]
            batch_actions_T = actions_T[idx]
            batch_actions_u = actions_u[idx]
            batch_old_logprobs = old_logprobs[idx]
            batch_advantages = advantages[idx]
            batch_returns = returns[idx]

            # Recompute log probs under current policy
            T_mu, u_mu = policy_net(batch_states)
            T_dist = torch.distributions.Normal(T_mu, std_T)
            u_dist = torch.distributions.Normal(u_mu, std_u)
            new_logprobs = T_dist.log_prob(batch_actions_T) + u_dist.log_prob(batch_actions_u).sum(dim=-1)

            # Ratio and clipped objective
            ratio = torch.exp(new_logprobs - batch_old_logprobs)
            surr1 = ratio * batch_advantages
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * batch_advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            values_pred = value_net(batch_states)
            value_loss = torch.nn.functional.mse_loss(values_pred, batch_returns)

            # Update policy
            opt_policy.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 0.5)
            opt_policy.step()

            # Update value
            opt_value.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), 0.5)
            opt_value.step()


def main():
    parser = argparse.ArgumentParser(description="PPO for pursuer follower.")
    parser.add_argument("--num_iters", type=int, default=200, help="Training iterations")
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per iteration")
    parser.add_argument("--epochs", type=int, default=10, help="PPO epochs per iteration")
    parser.add_argument("--batch_size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--max_time", type=float, default=12.0, help="Episode horizon (s)")
    parser.add_argument("--trigger_cost", type=float, default=3.0, help="Trigger penalty")
    parser.add_argument("--lr_policy", type=float, default=3e-4, help="Policy learning rate")
    parser.add_argument("--lr_value", type=float, default=1e-3, help="Value learning rate")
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
    pursuer_policy = FollowerPolicyDI(hidden=128, T_min=0.2, T_max=1.0,
                                      a_min=-system.a1_max, a_max=system.a1_max).to(device)
    pursuer_value = FollowerValueDI(hidden=128).to(device)

    opt_policy = optim.Adam(pursuer_policy.parameters(), lr=args.lr_policy)
    opt_value = optim.Adam(pursuer_value.parameters(), lr=args.lr_value)

    print("="*70)
    print("TRAINING PURSUER WITH PPO")
    print("="*70)
    print(f"Leader: Evader with periodic T2=1.0 (LQ-Nash control)")
    print(f"Follower: Pursuer learning (T1, u1) with PPO\n")

    # Tracking
    recent_returns = deque(maxlen=20)

    for it in range(args.num_iters):
        # Collect rollouts
        buffer = RolloutBuffer()
        episodes = []

        for _ in range(args.episodes):
            ep = sample_episode(system, evader_leader, pursuer_policy, pursuer_value,
                               buffer, device, max_time=args.max_time,
                               trigger_cost=args.trigger_cost)
            episodes.append(ep)

        if len(buffer.states) == 0:
            continue

        # PPO update
        ppo_update(pursuer_policy, pursuer_value, opt_policy, opt_value, buffer,
                  epochs=args.epochs, batch_size=args.batch_size)

        # Logging
        avg_return = np.mean([ep['return'] for ep in episodes])
        avg_cost = np.mean([ep['total_cost'] for ep in episodes])
        avg_dist = np.mean([ep['final_distance'] for ep in episodes])
        catch_rate = np.mean([float(ep['caught']) for ep in episodes])
        avg_triggers = np.mean([ep['num_triggers'] for ep in episodes])

        recent_returns.append(avg_return)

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
    torch.save(pursuer_value.state_dict(), "pursuit_results/pursuer_value_stackelberg.pt")
    print("\n✓ Saved PPO pursuer policy and value network")


if __name__ == "__main__":
    main()
