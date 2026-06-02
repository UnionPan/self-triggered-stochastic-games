"""
Visualize learned value function V₂(χ) for follower

Shows heatmaps of value function across different state dimensions
to diagnose what the algorithm actually learned.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from system_dynamics import BufferSystem
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks
from stackelberg_solver import StackelbergSolver


def visualize_value_function(networks, system, costs, save_path='value_heatmaps.png'):
    """
    Create comprehensive heatmaps of learned value function

    Shows:
    1. V₂(x, σ₂) - state vs follower clock (flow region)
    2. V₂(x, θ₂) - state vs follower control (boundary: σ₂=0)
    3. V₂(σ₁, σ₂) - clock dynamics
    4. V₂(θ₁, θ₂) - control interaction
    """

    # Create grid of values
    n_points = 25  # Reduced from 50 for faster visualization

    # State ranges
    x_range = np.linspace(-5, 15, n_points)
    sigma1_range = np.linspace(0.1, 5.0, n_points)
    theta1_range = np.linspace(0, 10, n_points)
    sigma2_range = np.linspace(0.1, 5.0, n_points)
    theta2_range = np.linspace(0, 8, n_points)

    # Fixed reference values (mid-range)
    x_ref = 5.0
    sigma1_ref = 2.5
    theta1_ref = 5.0
    sigma2_ref = 2.5
    theta2_ref = 4.0

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # =========================================================================
    # 1. V₂(x, σ₂) - Physical state vs Follower clock (FLOW REGION)
    # =========================================================================
    ax = axes[0, 0]
    V_grid = np.zeros((n_points, n_points))

    for i, x in enumerate(x_range):
        for j, sigma2 in enumerate(sigma2_range):
            chi = torch.tensor([[x, sigma1_ref, theta1_ref, sigma2, theta2_ref]], dtype=torch.float32)
            V_grid[j, i] = networks.follower_value(chi).item()

    im = ax.imshow(V_grid, extent=[x_range[0], x_range[-1], sigma2_range[0], sigma2_range[-1]],
                   origin='lower', aspect='auto', cmap='RdBu_r')
    ax.set_xlabel('State x', fontsize=12)
    ax.set_ylabel('Follower clock σ₂', fontsize=12)
    ax.set_title('V₂(x, σ₂) - Flow Region\n(σ₁=2.5, θ₁=5, θ₂=4)', fontsize=10)
    ax.axvline(x_ref, color='green', linestyle='--', alpha=0.5, label='x_ref=5')
    ax.legend(fontsize=8)
    plt.colorbar(im, ax=ax, label='V₂')

    # =========================================================================
    # 2. V₂(x, θ₂) - Physical state vs Follower control (BOUNDARY: σ₂≈0)
    # =========================================================================
    ax = axes[0, 1]
    V_grid = np.zeros((n_points, n_points))

    for i, x in enumerate(x_range):
        for j, theta2 in enumerate(theta2_range):
            chi = torch.tensor([[x, sigma1_ref, theta1_ref, 0.1, theta2]], dtype=torch.float32)
            V_grid[j, i] = networks.follower_value(chi).item()

    im = ax.imshow(V_grid, extent=[x_range[0], x_range[-1], theta2_range[0], theta2_range[-1]],
                   origin='lower', aspect='auto', cmap='RdBu_r')
    ax.set_xlabel('State x', fontsize=12)
    ax.set_ylabel('Follower control θ₂', fontsize=12)
    ax.set_title('V₂(x, θ₂) - Intervention Boundary\n(σ₁=2.5, θ₁=5, σ₂≈0)', fontsize=10)
    ax.axvline(x_ref, color='green', linestyle='--', alpha=0.5, label='x_ref=5')
    ax.legend(fontsize=8)
    plt.colorbar(im, ax=ax, label='V₂')

    # =========================================================================
    # 3. V₂(σ₁, σ₂) - Clock dynamics
    # =========================================================================
    ax = axes[0, 2]
    V_grid = np.zeros((n_points, n_points))

    for i, sigma1 in enumerate(sigma1_range):
        for j, sigma2 in enumerate(sigma2_range):
            chi = torch.tensor([[x_ref, sigma1, theta1_ref, sigma2, theta2_ref]], dtype=torch.float32)
            V_grid[j, i] = networks.follower_value(chi).item()

    im = ax.imshow(V_grid, extent=[sigma1_range[0], sigma1_range[-1], sigma2_range[0], sigma2_range[-1]],
                   origin='lower', aspect='auto', cmap='RdBu_r')
    ax.set_xlabel('Leader clock σ₁', fontsize=12)
    ax.set_ylabel('Follower clock σ₂', fontsize=12)
    ax.set_title('V₂(σ₁, σ₂) - Clock Dynamics\n(x=5, θ₁=5, θ₂=4)', fontsize=10)
    ax.plot([0, 5], [0, 5], 'k--', alpha=0.3, label='σ₁=σ₂')
    ax.legend(fontsize=8)
    plt.colorbar(im, ax=ax, label='V₂')

    # =========================================================================
    # 4. V₂(θ₁, θ₂) - Control interaction
    # =========================================================================
    ax = axes[1, 0]
    V_grid = np.zeros((n_points, n_points))

    for i, theta1 in enumerate(theta1_range):
        for j, theta2 in enumerate(theta2_range):
            chi = torch.tensor([[x_ref, sigma1_ref, theta1, sigma2_ref, theta2]], dtype=torch.float32)
            V_grid[j, i] = networks.follower_value(chi).item()

    im = ax.imshow(V_grid, extent=[theta1_range[0], theta1_range[-1], theta2_range[0], theta2_range[-1]],
                   origin='lower', aspect='auto', cmap='RdBu_r')
    ax.set_xlabel('Leader control θ₁', fontsize=12)
    ax.set_ylabel('Follower control θ₂', fontsize=12)
    ax.set_title('V₂(θ₁, θ₂) - Control Interaction\n(x=5, σ₁=2.5, σ₂=2.5)', fontsize=10)
    plt.colorbar(im, ax=ax, label='V₂')

    # =========================================================================
    # 5. V₂ vs x for different σ₂ (1D slices)
    # =========================================================================
    ax = axes[1, 1]

    for sigma2 in [0.1, 1.0, 2.5, 4.0, 5.0]:
        V_values = []
        for x in x_range:
            chi = torch.tensor([[x, sigma1_ref, theta1_ref, sigma2, theta2_ref]], dtype=torch.float32)
            V_values.append(networks.follower_value(chi).item())
        ax.plot(x_range, V_values, label=f'σ₂={sigma2:.1f}')

    ax.set_xlabel('State x', fontsize=12)
    ax.set_ylabel('V₂(x)', fontsize=12)
    ax.set_title('V₂ vs x for different σ₂\n(σ₁=2.5, θ₁=5, θ₂=4)', fontsize=10)
    ax.axvline(x_ref, color='green', linestyle='--', alpha=0.5, linewidth=1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # =========================================================================
    # 6. V₂ vs θ₂ for different x (Actor's control choice)
    # =========================================================================
    ax = axes[1, 2]

    for x in [0, 3, 5, 7, 10]:
        V_values = []
        for theta2 in theta2_range:
            chi = torch.tensor([[x, sigma1_ref, theta1_ref, 0.1, theta2]], dtype=torch.float32)
            V_values.append(networks.follower_value(chi).item())
        ax.plot(theta2_range, V_values, label=f'x={x:.0f}')

    ax.set_xlabel('Follower control θ₂', fontsize=12)
    ax.set_ylabel('V₂(θ₂)', fontsize=12)
    ax.set_title('V₂ vs θ₂ at Boundary (σ₂≈0)\nfor different states x', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nValue function heatmaps saved to: {save_path}")

    return fig


def print_value_statistics(networks, system):
    """Print basic statistics about the learned value function"""

    print("\n" + "="*70)
    print("VALUE FUNCTION STATISTICS")
    print("="*70)

    # Sample random states from reachable set
    n_samples = 1000
    x = 5.0 + torch.randn(n_samples) * 5.0  # Around reference
    x = torch.clamp(x, -10, 15)
    sigma1 = torch.rand(n_samples) * 4.9 + 0.1
    theta1 = torch.rand(n_samples) * 10.0
    sigma2 = torch.rand(n_samples) * 4.9 + 0.1
    theta2 = torch.rand(n_samples) * 8.0

    chi_samples = torch.stack([x, sigma1, theta1, sigma2, theta2], dim=1)
    values = networks.follower_value(chi_samples)

    print(f"\nOver {n_samples} random states:")
    print(f"  V₂ mean:   {values.mean().item():8.2f}")
    print(f"  V₂ std:    {values.std().item():8.2f}")
    print(f"  V₂ min:    {values.min().item():8.2f}")
    print(f"  V₂ max:    {values.max().item():8.2f}")
    print(f"  V₂ range:  {(values.max() - values.min()).item():8.2f}")

    # Check variation along each dimension
    print("\n" + "-"*70)
    print("Sensitivity Analysis (fixing other dims at midpoint):")
    print("-"*70)

    x_ref = 5.0
    chi_base = torch.tensor([[x_ref, 2.5, 5.0, 2.5, 4.0]])

    # Vary x
    x_vals = torch.tensor([0, 3, 5, 7, 10], dtype=torch.float32)
    chi_varied = chi_base.repeat(len(x_vals), 1)
    chi_varied[:, 0] = x_vals
    V_x = networks.follower_value(chi_varied)
    print(f"\n  Varying x ∈ [0, 10]:")
    print(f"    V₂ range: {(V_x.max() - V_x.min()).item():.2f}")

    # Vary σ₂
    sigma2_vals = torch.tensor([0.1, 1.0, 2.5, 4.0, 5.0], dtype=torch.float32)
    chi_varied = chi_base.repeat(len(sigma2_vals), 1)
    chi_varied[:, 3] = sigma2_vals
    V_sigma2 = networks.follower_value(chi_varied)
    print(f"\n  Varying σ₂ ∈ [0.1, 5.0]:")
    print(f"    V₂ range: {(V_sigma2.max() - V_sigma2.min()).item():.2f}")

    # Vary θ₂
    theta2_vals = torch.tensor([0, 2, 4, 6, 8], dtype=torch.float32)
    chi_varied = chi_base.repeat(len(theta2_vals), 1)
    chi_varied[:, 4] = theta2_vals
    V_theta2 = networks.follower_value(chi_varied)
    print(f"\n  Varying θ₂ ∈ [0, 8]:")
    print(f"    V₂ range: {(V_theta2.max() - V_theta2.min()).item():.2f}")

    print("\n" + "="*70)


if __name__ == "__main__":
    import sys

    # Setup
    torch.manual_seed(42)
    device = torch.device('cpu')

    system = BufferSystem(delta=0.5, x_ref=5.0)
    costs = CostFunctions(x_ref=5.0, alpha1=0.1, alpha2=0.1,
                         K1=2.0, lambda1=-0.5,
                         K2=1.0, lambda2=-0.2,
                         gamma=0.1)

    # Parse command line args
    hidden_dim = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    inner_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 500

    networks = StackelbergNetworks(leader_hidden=hidden_dim, follower_hidden=hidden_dim)
    networks.leader_policy.to(device)
    networks.follower.to(device)

    solver = StackelbergSolver(system, costs, networks,
                              num_trajectories=16,
                              lr_follower=1e-3)

    # Train
    print(f"\nTraining with hidden_dim={hidden_dim}, inner_iters={inner_iters}...")
    print("="*70)
    solver.inner_loop_actor_critic(num_iterations=inner_iters, verbose=True)

    # Visualize
    print_value_statistics(networks, system)
    visualize_value_function(networks, system, costs,
                            save_path=f'value_heatmaps_h{hidden_dim}_i{inner_iters}.png')

    print("\nDone! Check the heatmaps to see what the value function learned.")
