"""
Visualize learned trigger policy with respect to opponent clock (σ₂)
Shows how pursuer's trigger timing adapts to evader's remaining time
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({"font.size": 14})

from relative_double_integrator import RelativeDoubleIntegrator
from follower_networks_di import FollowerPolicyDI

try:
    from stable_baselines3 import PPO
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


def main():
    base_dir = Path(__file__).resolve().parent
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    system = RelativeDoubleIntegrator(a1_max=1.4, a2_max=0.7,
                                     T1_bounds=(0.2, 1.0), T2_bounds=(0.5, 2.0))

    # Load trained policy: prefer SB3 PPO, fallback to torch follower
    sb3_path = base_dir / "pursuit_results" / "pursuer_ppo_sb3.zip"
    torch_path = base_dir / "pursuit_results" / "pursuer_policy_stackelberg.pt"

    def sb3_policy_fn(model, chi: torch.Tensor):
        obs = chi.detach().cpu().numpy().flatten()
        action, _ = model.predict(obs, deterministic=True)
        T = torch.tensor([float(action[0])], device=chi.device)
        u = torch.tensor([[float(action[1]), float(action[2])]], device=chi.device)
        return T, u

    if SB3_AVAILABLE and sb3_path.exists():
        model = PPO.load(sb3_path, device="cpu")
        policy_fn = lambda chi: sb3_policy_fn(model, chi)
        print(f"✓ Loaded SB3 PPO policy from {sb3_path}\n")
    elif torch_path.exists():
        pursuer_policy = FollowerPolicyDI(hidden=64, T_min=0.2, T_max=1.0,
                                          a_min=-system.a1_max, a_max=system.a1_max).to(device)
        pursuer_policy.load_state_dict(torch.load(torch_path, map_location=device))
        pursuer_policy.eval()
        policy_fn = lambda chi: pursuer_policy(chi)
        print(f"✓ Loaded PyTorch policy from {torch_path}\n")
    else:
        print("Error: no policy found (neither SB3 zip nor torch checkpoint).")
        return

    #=== Visualization 1: T1 vs σ₂ for different distances ===
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Vary opponent clock σ₂
    sigma2_vals = np.linspace(0.5, 2.0, 50)

    # Different initial distances
    distances = [2.0, 4.0, 6.0, 8.0]
    colors = ['darkblue', 'steelblue', 'orange', 'darkred']

    ax = axes[0, 0]
    for dist, color in zip(distances, colors):
        T1_vals = []
        for sigma2 in sigma2_vals:
            # State: [px, py, vx, vy, σ₁, σ₂, u1x, u1y, u2x, u2y]
            # Set pursuer clock σ₁=0.5 (about to trigger), vary σ₂
            chi = torch.tensor([[dist, 0.0, 0.0, 0.0, 0.5, sigma2, 0.0, 0.0, 0.0, 0.0]],
                              dtype=torch.float32, device=device)
            with torch.no_grad():
                T1, _ = policy_fn(chi)
            T1_vals.append(T1.item())

        ax.plot(sigma2_vals, T1_vals, label=f'dist={dist}', color=color, linewidth=2)

    ax.set_xlabel('Opponent clock σ₂ (evader time to trigger)')
    ax.set_ylabel('Pursuer trigger time T1')
    ax.set_title('Strategic Timing: How Pursuer Adapts to Evader Clock')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(system.T1_min, color='k', linestyle='--', alpha=0.5, label=f'T_min={system.T1_min}')
    ax.axhline(system.T1_max, color='k', linestyle='--', alpha=0.5, label=f'T_max={system.T1_max}')

    #=== Visualization 2: Control magnitude vs σ₂ ===
    ax = axes[0, 1]
    for dist, color in zip(distances, colors):
        u1_mags = []
        for sigma2 in sigma2_vals:
            chi = torch.tensor([[dist, 0.0, 0.0, 0.0, 0.5, sigma2, 0.0, 0.0, 0.0, 0.0]],
                              dtype=torch.float32, device=device)
            with torch.no_grad():
                _, u1 = policy_fn(chi)
            u1_mags.append(torch.norm(u1).item())

        ax.plot(sigma2_vals, u1_mags, label=f'dist={dist}', color=color, linewidth=2)

    ax.set_xlabel('Opponent clock σ₂ (evader time to trigger)')
    ax.set_ylabel('Control magnitude ||u1||')
    ax.set_title('Control Effort vs Opponent Clock')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(system.a1_max, color='k', linestyle='--', alpha=0.5, label=f'a_max={system.a1_max}')

    #=== Visualization 3: T1 vs distance for different σ₂ ===
    ax = axes[1, 0]
    dist_vals = np.linspace(1.0, 10.0, 50)
    sigma2_samples = [0.5, 1.0, 1.5, 2.0]
    colors2 = ['darkgreen', 'green', 'yellowgreen', 'gold']

    for sigma2, color in zip(sigma2_samples, colors2):
        T1_vals = []
        for dist in dist_vals:
            chi = torch.tensor([[dist, 0.0, 0.0, 0.0, 0.5, sigma2, 0.0, 0.0, 0.0, 0.0]],
                              dtype=torch.float32, device=device)
            with torch.no_grad():
                T1, _ = policy_fn(chi)
            T1_vals.append(T1.item())

        ax.plot(dist_vals, T1_vals, label=f'σ₂={sigma2}', color=color, linewidth=2)

    ax.set_xlabel('Distance to evader')
    ax.set_ylabel('Pursuer trigger time T1')
    ax.set_title('Trigger Time vs Distance (for different opponent clocks)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    #=== Visualization 4: Heatmap of T1(distance, σ₂) ===
    ax = axes[1, 1]
    dist_vals = np.linspace(1.0, 10.0, 30)
    sigma2_vals_hm = np.linspace(0.5, 2.0, 30)
    T1_grid = np.zeros((len(sigma2_vals_hm), len(dist_vals)))

    for i, sigma2 in enumerate(sigma2_vals_hm):
        for j, dist in enumerate(dist_vals):
            chi = torch.tensor([[dist, 0.0, 0.0, 0.0, 0.5, sigma2, 0.0, 0.0, 0.0, 0.0]],
                              dtype=torch.float32, device=device)
            with torch.no_grad():
                T1, _ = policy_fn(chi)
            T1_grid[i, j] = T1.item()

    im = ax.imshow(T1_grid, aspect='auto', origin='lower',
                   extent=[dist_vals[0], dist_vals[-1], sigma2_vals_hm[0], sigma2_vals_hm[-1]],
                   cmap='viridis')
    ax.set_xlabel('Distance to evader')
    ax.set_ylabel('Opponent clock σ₂')
    ax.set_title('Heatmap: Pursuer Trigger Time T1(distance, σ₂)')
    plt.colorbar(im, ax=ax, label='T1')

    plt.tight_layout()
    out_path = base_dir / 'pursuit_results' / 'trigger_policy_vs_opponent_clock.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to {out_path}")
    plt.show()

    # Print some insights
    print("\n" + "="*70)
    print("STRATEGIC TIMING INSIGHTS")
    print("="*70)

    # Test a few key scenarios
    scenarios = [
        ("Close, evader about to trigger", [2.0, 0.0, 0.0, 0.0, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0]),
        ("Close, evader locked in", [2.0, 0.0, 0.0, 0.0, 0.5, 1.8, 0.0, 0.0, 0.0, 0.0]),
        ("Far, evader about to trigger", [8.0, 0.0, 0.0, 0.0, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0]),
        ("Far, evader locked in", [8.0, 0.0, 0.0, 0.0, 0.5, 1.8, 0.0, 0.0, 0.0, 0.0]),
    ]

    for desc, state in scenarios:
        chi = torch.tensor([state], dtype=torch.float32, device=device)
        with torch.no_grad():
            T1, u1 = policy_fn(chi)
        print(f"{desc:30s}: T1={T1.item():.3f}, ||u1||={torch.norm(u1).item():.3f}")


if __name__ == "__main__":
    main()
