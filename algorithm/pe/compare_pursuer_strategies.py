"""
Compare Pursuer Strategies:
1. Nash baseline: Continuous feedback (no triggers, both observe state each step)
2. Strategic pursuer: Evader uses periodic Nash with ZOH, pursuer self-triggered
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from relative_double_integrator import RelativeDoubleIntegrator, running_cost_pursuer
from game_riccati import compute_game_riccati
from follower_networks_di import FollowerPolicyDI

try:
    from stable_baselines3 import PPO
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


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


class AdaptiveEvaderLeader:
    """
    Heuristic evader timing: Nash control with dwell shortened when pursuer's
    clock is long (to replan sooner) and lengthened when pursuer just triggered.
    """
    def __init__(self, system: RelativeDoubleIntegrator, P: torch.Tensor, T2_min: float = None, T2_max: float = None, aggressiveness: float = 0.7):
        self.system = system
        self.P = P
        self.T2_min = T2_min if T2_min is not None else system.T2_min
        self.T2_max = T2_max if T2_max is not None else system.T2_max
        self.span = self.T2_max - self.T2_min
        self.aggr = aggressiveness
        self.B2T = torch.tensor([[0, 0, -1, 0],
                                 [0, 0, 0, -1]], dtype=torch.float32, device=P.device)

    def __call__(self, chi: torch.Tensor):
        z = chi[:, 0:4]
        sigma1 = chi[:, 4:5]
        # Nash control
        u = (1.0 / 2.0) * (self.B2T @ (self.P @ z.T)).T
        norms = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a2_max / norms, max=1.0)
        u = u * scale
        # Timing adaptation: shorter dwell when pursuer clock is long
        sigma1_norm = torch.clamp(sigma1 / self.system.T1_max, 0.0, 1.0)
        T = self.T2_min + self.span * (1.0 - self.aggr * sigma1_norm)
        T = torch.clamp(T, self.T2_min, self.T2_max).view(-1)
        return T, u


class PeriodicPursuerPolicy:
    """Periodic pursuer using LQ-Nash control"""
    def __init__(self, system: RelativeDoubleIntegrator, P: torch.Tensor, T1: float):
        self.system = system
        self.P = P
        self.T1 = T1
        self.B1T = torch.tensor([[0, 0, 1, 0],
                                 [0, 0, 0, 1]], dtype=torch.float32, device=P.device)

    def __call__(self, chi: torch.Tensor):
        z = chi[:, 0:4]
        u = -(1.0 / 1.0) * (self.B1T @ (self.P @ z.T)).T  # r1=1.0
        norms = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a1_max / norms, max=1.0)
        u = u * scale
        T = torch.full((z.shape[0],), self.T1, device=z.device)
        return T, u


class StrategicPursuerFollower:
    """
    Self-triggered pursuer: Nash control direction, adaptive dwell based on
    distance and evader's remaining dwell (shorter when far or when evader is
    locked-in with a long σ₂).
    """
    def __init__(self, system: RelativeDoubleIntegrator, P: torch.Tensor):
        self.system = system
        self.P = P
        self.B1T = torch.tensor([[0, 0, 1, 0],
                                 [0, 0, 0, 1]], dtype=torch.float32, device=P.device)

    def __call__(self, chi: torch.Tensor):
        z = chi[:, 0:4]
        dist = torch.norm(z[:, :2], dim=-1, keepdim=True)
        # Nash direction
        u = -(self.B1T @ (self.P @ z.T)).T
        norms = torch.norm(u, dim=-1, keepdim=True) + 1e-9
        scale = torch.clamp(self.system.a1_max / norms, max=1.0)
        u = u * scale

        # Aggressive timing: always trigger at the fastest allowed rate to exploit ZOH evader
        T = torch.full((z.shape[0],), self.system.T1_min, device=z.device)
        return T, u


class SB3PolicyWrapper:
    """Wrapper to adapt SB3 PPO model to the expected interface"""
    def __init__(self, sb3_model):
        self.model = sb3_model

    def __call__(self, chi: torch.Tensor):
        """
        Expected interface: chi (batch, 10) -> (T, u) where T is (batch,), u is (batch, 2)
        SB3 interface: obs (10,) -> action [T1, u1x, u1y] (3,)
        """
        # Convert to numpy for SB3 - need to flatten for single observation
        obs = chi.detach().cpu().numpy().flatten()

        # Get action from SB3 model (deterministic for evaluation)
        action, _ = self.model.predict(obs, deterministic=True)

        # action is (3,) array: [T1, u1x, u1y]
        # Parse action and reshape for expected output
        T = torch.tensor([[float(action[0])]], dtype=torch.float32, device=chi.device)
        u = torch.tensor([[float(action[1]), float(action[2])]], dtype=torch.float32, device=chi.device)

        return T, u


def simulate_periodic_evader(system, pursuer_policy, evader_policy, z0, dt=0.01,
                             max_time=15.0, max_events=200, catch_tol: float = 0.3,
                             trigger_cost: float = 6.0):
    """Simulate ZOH timing: evader periodic leader, pursuer uses provided (possibly learned) policy."""
    device = z0.device

    # Initialize augmented state
    sigma1 = torch.tensor([1.0], device=device)
    sigma2 = torch.tensor([1.0], device=device)
    u1 = torch.zeros(1, 2, device=device)
    u2 = torch.zeros(1, 2, device=device)
    chi = torch.cat([z0.view(1, 4), sigma1.view(1, 1), sigma2.view(1, 1), u1, u2], dim=1)

    # Tracking
    times = [0.0]
    states = [z0.detach().cpu().numpy()]
    distances = [torch.norm(z0[:2]).item()]
    pursuer_pos = [np.array([0.0, 0.0])]
    evader_pos = [(-z0[:2]).detach().cpu().numpy()]
    p_vel = torch.tensor([[z0[2].item(), z0[3].item()]], device=device)
    e_vel = torch.zeros(1, 2, device=device)
    pursuer_triggers = []
    evader_triggers = []
    costs = []

    t = 0.0
    events = 0
    total_cost = 0.0

    while t < max_time and events < max_events:
        tau = torch.minimum(sigma1, sigma2).item()
        steps = max(1, int(tau / dt))
        dt_actual = tau / steps

        # Flow phase
        for _ in range(steps):
            z = chi[:, 0:4]
            u1_curr = chi[:, 6:8]
            u2_curr = chi[:, 8:10]

            # Integrate dynamics
            z_next = z.clone()
            z_next[:, 0] = z[:, 0] + dt_actual * z[:, 2]
            z_next[:, 1] = z[:, 1] + dt_actual * z[:, 3]
            z_next[:, 2] = z[:, 2] + dt_actual * (u1_curr[:, 0] - u2_curr[:, 0])
            z_next[:, 3] = z[:, 3] + dt_actual * (u1_curr[:, 1] - u2_curr[:, 1])
            chi[:, 0:4] = z_next

            # Absolute positions/velocities (assume p''=u1, e''=u2)
            p_vel = p_vel + dt_actual * u1_curr
            e_vel = e_vel + dt_actual * u2_curr
            p_pos_next = pursuer_pos[-1] + dt_actual * p_vel.detach().cpu().numpy()[0]
            e_pos_next = evader_pos[-1] + dt_actual * e_vel.detach().cpu().numpy()[0]
            pursuer_pos.append(p_pos_next)
            evader_pos.append(e_pos_next)

            # Accumulate running cost
            cost = running_cost_pursuer(z, u1_curr, Q_pos=1.0, R=0.01).item()
            total_cost += dt_actual * cost

            # Update timers
            sigma1 = sigma1 - dt_actual
            sigma2 = sigma2 - dt_actual
            chi[:, 4] = sigma1
            chi[:, 5] = sigma2

            t += dt_actual
            times.append(t)
            states.append(z_next.detach().cpu().numpy()[0])
            distances.append(torch.norm(z_next[:, :2]).item())
            costs.append(total_cost)

            if t >= max_time:
                break
            if distances[-1] <= catch_tol:
                break

        # Trigger events
        pursuer_act = sigma1.item() <= 1e-6
        evader_act = sigma2.item() <= 1e-6

        if evader_act:
            T2, u2_new = evader_policy(chi)
            sigma2 = T2.view(1)
            u2 = u2_new
            chi[:, 5] = sigma2
            chi[:, 8:10] = u2
            evader_triggers.append(t)
            events += 1

        if pursuer_act:
            T1, u1_new = pursuer_policy(chi)
            sigma1 = T1.view(1)
            u1 = u1_new
            chi[:, 4] = sigma1
            chi[:, 6:8] = u1
            pursuer_triggers.append(t)
            total_cost += trigger_cost  # Trigger cost
            events += 1

    return {
        'times': np.array(times),
        'states': np.array(states),
        'distances': np.array(distances),
        'pursuer_triggers': np.array(pursuer_triggers),
        'evader_triggers': np.array(evader_triggers),
        'costs': np.array(costs) if costs else np.array([0.0]),
        'total_cost': total_cost,
        'final_distance': distances[-1],
        'pursuer_pos': np.array(pursuer_pos),
        'evader_pos': np.array(evader_pos)
    }


def simulate_continuous_nash(system, P, z0, dt=0.005, max_time=15.0, catch_tol: float = 0.3,
                             r1: float = 1.0, r2: float = 2.0):
    """Continuous feedback baseline: both players observe state every step (no triggers)."""
    device = z0.device
    B1T = torch.tensor([[0, 0, 1, 0],
                        [0, 0, 0, 1]], dtype=torch.float32, device=device)
    B2T = torch.tensor([[0, 0, -1, 0],
                        [0, 0, 0, -1]], dtype=torch.float32, device=device)

    t = 0.0
    z = z0.view(1, 4)
    times = [0.0]
    states = [z.detach().cpu().numpy()[0]]
    distances = [torch.norm(z[:, :2]).item()]
    costs = [0.0]
    pursuer_pos = [np.array([0.0, 0.0])]
    evader_pos = [(-z0[:2]).detach().cpu().numpy()]
    p_vel = torch.tensor([[z0[2].item(), z0[3].item()]], device=device)
    e_vel = torch.zeros(1, 2, device=device)
    total_cost = 0.0

    while t < max_time:
        # Continuous Nash controls
        u1 = -(1.0 / r1) * (B1T @ (P @ z.T)).T
        u2 = +(1.0 / r2) * (B2T @ (P @ z.T)).T
        u1 = system.clip_control(u1, is_leader=True)
        u2 = system.clip_control(u2, is_leader=False)

        # Integrate dynamics with fresh feedback (no hold)
        z_next = z.clone()
        z_next[:, 0] = z[:, 0] + dt * z[:, 2]
        z_next[:, 1] = z[:, 1] + dt * z[:, 3]
        z_next[:, 2] = z[:, 2] + dt * (u1[:, 0] - u2[:, 0])
        z_next[:, 3] = z[:, 3] + dt * (u1[:, 1] - u2[:, 1])
        z = z_next

        # Absolute positions/velocities
        p_vel = p_vel + dt * u1
        e_vel = e_vel + dt * u2
        p_pos_next = pursuer_pos[-1] + dt * p_vel.detach().cpu().numpy()[0]
        e_pos_next = evader_pos[-1] + dt * e_vel.detach().cpu().numpy()[0]
        pursuer_pos.append(p_pos_next)
        evader_pos.append(e_pos_next)

        # Running cost for pursuer
        cost = running_cost_pursuer(z, u1, Q_pos=1.0, R=0.01).item()
        total_cost += dt * cost

        t += dt
        times.append(t)
        states.append(z.detach().cpu().numpy()[0])
        distances.append(torch.norm(z[:, :2]).item())
        costs.append(total_cost)

        if distances[-1] <= catch_tol:
            break

    return {
        'times': np.array(times),
        'states': np.array(states),
        'distances': np.array(distances),
        'pursuer_triggers': np.array([]),  # no triggers in continuous baseline
        'evader_triggers': np.array([]),
        'costs': np.array(costs),
        'total_cost': total_cost,
        'final_distance': distances[-1],
        'pursuer_pos': np.array(pursuer_pos),
        'evader_pos': np.array(evader_pos)
    }


def main():
    base_dir = Path(__file__).resolve().parent
    device = torch.device('cpu')
    # Match SB3 training env: wider dwell span and higher trigger cost
    system = RelativeDoubleIntegrator(a1_max=1.4, a2_max=0.7,
                                     T1_bounds=(0.2, 10.0), T2_bounds=(0.2, 10.0))

    # LQ-Nash Riccati solution
    P_np = compute_game_riccati((1.0, 1.0, 0.0), qv=8.0, r1=1.0, r2=2.0)
    P = torch.tensor(P_np, dtype=torch.float32, device=device)

    # Evader = Leader with adaptive timing heuristic
    evader_periodic = AdaptiveEvaderLeader(system, P, T2_min=system.T2_min, T2_max=system.T2_max)

    # Pursuer strategies
    pursuer_periodic = PeriodicPursuerPolicy(system, P, T1=1.0)  # Nash baseline

    # Load trained Stackelberg pursuer follower - try SB3 first, then PyTorch, then heuristic
    sb3_model_path = base_dir / "pursuit_results" / "pursuer_ppo_sb3.zip"
    pytorch_model_path = base_dir / "pursuit_results" / "pursuer_policy_stackelberg.pt"

    if SB3_AVAILABLE and sb3_model_path.exists():
        # Load SB3 PPO model
        sb3_model = PPO.load(sb3_model_path)
        pursuer_strategic = SB3PolicyWrapper(sb3_model)
        print(f"✓ Loaded SB3 PPO model from {sb3_model_path}")
    elif pytorch_model_path.exists():
        # Load PyTorch model
        pursuer_learned = FollowerPolicyDI(hidden=64, T_min=0.2, T_max=1.0,
                                           a_min=-system.a1_max, a_max=system.a1_max).to(device)
        pursuer_learned.load_state_dict(torch.load(pytorch_model_path, map_location=device))
        pursuer_learned.eval()
        pursuer_strategic = pursuer_learned
        print(f"✓ Loaded PyTorch model from {pytorch_model_path}")
    else:
        # Fallback to heuristic
        pursuer_strategic = StrategicPursuerFollower(system, P)
        print(f"⚠ No trained model found, using heuristic pursuer")

    # Initial state (same for both)
    # Relative state z = p - e with initial positions p=(0,0), e=(5,3);
    # add slight initial velocity offset to induce curved paths
    z0 = torch.tensor([-5.0, -3.0, 0.6, -0.4], dtype=torch.float32, device=device)

    print("="*70)
    print("COMPARING PURSUER STRATEGIES")
    print("="*70)
    print(f"Initial state: px={z0[0]:.1f}, py={z0[1]:.1f}, vx={z0[2]:.1f}, vy={z0[3]:.1f}")
    print(f"Initial distance: {torch.norm(z0[:2]).item():.2f}\n")

    # Run simulations
    print("Running Nash baseline (continuous feedback, no triggers)...")
    result_continuous = simulate_continuous_nash(system, P, z0)

    print("Running Stackelberg (pursuer learned self-triggered)...")
    result_stackelberg = simulate_periodic_evader(system, pursuer_strategic, evader_periodic, z0,
                                                  trigger_cost=5.0)

    # Print comparison
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"{'Strategy':<32} {'Final Dist':<12} {'Total Cost':<12} {'P Triggers':<12} {'E Triggers'}")
    print("-"*70)
    print(f"{'Nash baseline (continuous)':<32} {result_continuous['final_distance']:<12.3f} "
          f"{result_continuous['total_cost']:<12.3f} {len(result_continuous['pursuer_triggers']):<12} "
          f"{len(result_continuous['evader_triggers'])}")
    print(f"{'Periodic E, learned P (ZOH)':<32} {result_stackelberg['final_distance']:<12.3f} "
          f"{result_stackelberg['total_cost']:<12.3f} {len(result_stackelberg['pursuer_triggers']):<12} "
          f"{len(result_stackelberg['evader_triggers'])}")

    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Trajectories
    ax = axes[0, 0]
    p_traj_nash = result_continuous['pursuer_pos']
    e_traj_nash = result_continuous['evader_pos']
    p_traj_stack = result_stackelberg['pursuer_pos']
    e_traj_stack = result_stackelberg['evader_pos']

    ax.plot(p_traj_nash[:, 0], p_traj_nash[:, 1], 'b-', label='Pursuer (Nash)', linewidth=2)
    ax.plot(e_traj_nash[:, 0], e_traj_nash[:, 1], 'b--', label='Evader (Nash)', linewidth=2, alpha=0.7)
    ax.plot(p_traj_stack[:, 0], p_traj_stack[:, 1], 'r-', label='Pursuer (periodic E / learned P)', linewidth=2)
    ax.plot(e_traj_stack[:, 0], e_traj_stack[:, 1], 'r--', label='Evader (periodic E / learned P)', linewidth=2, alpha=0.7)

    # Mark starts/ends
    ax.plot(p_traj_stack[0, 0], p_traj_stack[0, 1], 'go', markersize=10, label='Start')
    ax.plot(p_traj_nash[-1, 0], p_traj_nash[-1, 1], 'b^', markersize=10, label='End Nash P')
    ax.plot(p_traj_stack[-1, 0], p_traj_stack[-1, 1], 'r^', markersize=10, label='End Stack P')

    # Mark triggers along trajectories (red = pursuer, orange = evader) for Stackelberg case
    for t in result_stackelberg['pursuer_triggers']:
        idx = np.searchsorted(result_stackelberg['times'], t)
        idx = min(idx, len(p_traj_stack) - 1)
        ax.scatter(p_traj_stack[idx, 0], p_traj_stack[idx, 1], c='red', s=12, alpha=0.5)
    for t in result_stackelberg['evader_triggers']:
        idx = np.searchsorted(result_stackelberg['times'], t)
        idx = min(idx, len(e_traj_stack) - 1)
        ax.scatter(e_traj_stack[idx, 0], e_traj_stack[idx, 1], c='orange', s=12, alpha=0.5)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Absolute Trajectories (pursuer solid, evader dashed)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Distance over time
    ax = axes[0, 1]
    ax.plot(result_continuous['times'], result_continuous['distances'], 'b-', label='Nash (continuous)', linewidth=2)
    ax.plot(result_stackelberg['times'], result_stackelberg['distances'], 'r-',
            label='Periodic E / learned P', linewidth=2)
    # Mark triggers
    first_p = True
    for t in result_stackelberg['pursuer_triggers']:
        ax.axvline(t, color='red', alpha=0.25, linestyle='-', linewidth=0.7,
                   label='P triggers (strategic)' if first_p else None)
        first_p = False
    first_e = True
    for t in result_stackelberg['evader_triggers']:
        ax.axvline(t, color='orange', alpha=0.25, linestyle='--', linewidth=0.7,
                   label='E triggers (periodic)' if first_e else None)
        first_e = False
    ax.set_xlabel('Time')
    ax.set_ylabel('Distance ||p-e||')
    ax.set_title('Distance vs Time (vertical lines = triggers)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Cumulative cost
    ax = axes[1, 0]
    ax.plot(result_continuous['times'][:len(result_continuous['costs'])], result_continuous['costs'],
            'b-', label='Nash (continuous)', linewidth=2)
    ax.plot(result_stackelberg['times'][:len(result_stackelberg['costs'])], result_stackelberg['costs'],
            'r-', label='Periodic E / learned P', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Cumulative Cost')
    ax.set_title('Total Cost Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Trigger comparison
    ax = axes[1, 1]
    strategies = ['Nash\n(continuous)', 'Periodic E /\nlearned P']
    p_triggers = [len(result_continuous['pursuer_triggers']), len(result_stackelberg['pursuer_triggers'])]
    e_triggers = [len(result_continuous['evader_triggers']), len(result_stackelberg['evader_triggers'])]
    x = np.arange(len(strategies))
    width = 0.35
    ax.bar(x - width/2, p_triggers, width, label='Pursuer triggers', color='steelblue')
    ax.bar(x + width/2, e_triggers, width, label='Evader triggers', color='salmon')
    ax.set_ylabel('Number of triggers')
    ax.set_title('Trigger Count Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    out_path = base_dir / 'pursuit_results' / 'pursuer_strategy_comparison.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved comparison plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
