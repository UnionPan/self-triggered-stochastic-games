"""
Minimal inner-loop sanity check with fixed leader policy.

Goal: verify follower actor-critic actually learns a state-dependent
policy/value when the leader is frozen. Keeps runtime short on CPU.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from system_dynamics import BufferSystem
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks
from stackelberg_solver import StackelbergSolver


def run_test():
    torch.manual_seed(0)
    device = torch.device("cpu")

    # Simple system
    system = BufferSystem(delta=0.5, x_ref=5.0)

    # Simpler costs with mild state-dependent urgency for state variation
    # Goal: Create enough structure for state-dependent policy without over-complicating
    costs = CostFunctions(
        x_ref=5.0,
        alpha1=0.1,
        alpha2=0.5,     # moderate control penalty (between 0.3 and 1.0)
        K1=2.0,
        lambda1=-0.5,
        K2=1.0,
        lambda2=-0.1,   # mild reward for waiting
        beta1=0.0,      # no urgency for defender
        beta2=1.0,      # mild state-dependent urgency for adversary
        eta1=0.0,       # no quadratic penalties
        eta2=0.0,
        gamma=0.1,
    )

    # Small networks with embedded leader params (3D) to avoid noisy conditioning
    networks = StackelbergNetworks(
        leader_hidden=16,
        follower_hidden=32,
        embed_dim=3,
        trainable_embedding=True,
    )
    networks.leader_policy.to(device)
    networks.follower.to(device)

    solver = StackelbergSolver(
        system=system,
        costs=costs,
        networks=networks,
        num_trajectories=8,       # light sampler
        lr_follower=1e-3,
        lr_follower_policy=2e-3,  # faster actor updates
    )

    print("\nRunning inner-loop actor-critic (leader fixed)...")
    print("Early stopping enabled - will stop when policy variation plateaus\n")
    residual = solver.inner_loop_actor_critic(
        num_iterations=300,  # Max iterations (early stopping will likely trigger earlier)
        critic_steps_per_actor=4,  # more frequent actor steps
        verbose=True,
        early_stopping=True,
        early_stop_patience=3,
    )
    print(f"\nFinal Bellman residual: {residual:.4f}")

    # Probe learned policy at the intervention boundary (σ₂≈0)
    xs = torch.linspace(0, 10, 11)
    T2_list, theta2_list = [], []
    for x in xs:
        chi = torch.tensor([[x.item(), 2.0, 5.0, 0.0, 4.0]])
        T2, theta2 = networks.follower_policy(chi)
        T2_list.append(T2.item())
        theta2_list.append(theta2.item())

    print("\nFollower policy at σ₂=0 across states x∈[0,10]:")
    for x, T2, th2 in zip(xs, T2_list, theta2_list):
        print(f"  x={x:4.1f} -> T₂={T2:5.3f}, θ₂={th2:5.3f}")

    print("\nSummary:")
    print(f"  T₂ mean/std/range: {torch.tensor(T2_list).mean():.3f} / "
          f"{torch.tensor(T2_list).std():.3f} / "
          f"[{min(T2_list):.3f},{max(T2_list):.3f}]")
    print(f"  θ₂ mean/std/range: {torch.tensor(theta2_list).mean():.3f} / "
          f"{torch.tensor(theta2_list).std():.3f} / "
          f"[{min(theta2_list):.3f},{max(theta2_list):.3f}]")

    # Visualize policy sensitivity to leader clock σ₁ at boundary σ₂=0
    sigma1_vals = torch.linspace(0.1, 5.0, 50)
    x_choices = [3.0, 5.0, 7.0]
    theta1_fixed = 5.0
    theta2_hold = 4.0

    plt.figure(figsize=(10, 4))
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    for x_val in x_choices:
        T2_curve = []
        th2_curve = []
        for s1 in sigma1_vals:
            chi = torch.tensor([[x_val, s1.item(), theta1_fixed, 0.0, theta2_hold]], dtype=torch.float32)
            T2, theta2 = networks.follower_policy(chi)
            T2_curve.append(T2.item())
            th2_curve.append(theta2.item())
        ax1.plot(sigma1_vals.numpy(), T2_curve, label=f"x={x_val}")
        ax2.plot(sigma1_vals.numpy(), th2_curve, label=f"x={x_val}")

    ax1.set_title("T₂ vs leader clock σ₁ (σ₂≈0)")
    ax1.set_xlabel("σ₁")
    ax1.set_ylabel("T₂")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("θ₂ vs leader clock σ₁ (σ₂≈0)")
    ax2.set_xlabel("σ₁")
    ax2.set_ylabel("θ₂")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("policy_vs_sigma1.png", dpi=150, bbox_inches="tight")
    print("\nSaved policy clock sensitivity plot: policy_vs_sigma1.png")

    # Visualize leader policy vs (x, σ₂) for a fixed θ₂ slice
    x_grid = np.linspace(0.0, 10.0, 50)
    sigma2_grid = np.linspace(0.1, 5.0, 50)
    theta2_fixed = 4.0
    T1_grid = np.zeros((len(sigma2_grid), len(x_grid)))
    th1_grid = np.zeros_like(T1_grid)

    for i, x_val in enumerate(x_grid):
        for j, s2 in enumerate(sigma2_grid):
            chi = torch.tensor([[x_val, 2.5, 5.0, s2, theta2_fixed]], dtype=torch.float32)
            T1, th1 = networks.leader_policy.forward_augmented(chi)
            T1_grid[j, i] = T1.item()
            th1_grid[j, i] = th1.item()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im1 = axes[0].imshow(
        T1_grid,
        extent=[x_grid[0], x_grid[-1], sigma2_grid[0], sigma2_grid[-1]],
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    axes[0].set_title("Leader T₁(x, σ₂) | θ₂ fixed at 4")
    axes[0].set_xlabel("State x")
    axes[0].set_ylabel("Adversary clock σ₂")
    plt.colorbar(im1, ax=axes[0], label="T₁")

    im2 = axes[1].imshow(
        th1_grid,
        extent=[x_grid[0], x_grid[-1], sigma2_grid[0], sigma2_grid[-1]],
        origin="lower",
        aspect="auto",
        cmap="plasma",
    )
    axes[1].set_title("Leader θ₁(x, σ₂) | θ₂ fixed at 4")
    axes[1].set_xlabel("State x")
    axes[1].set_ylabel("Adversary clock σ₂")
    plt.colorbar(im2, ax=axes[1], label="θ₁")

    plt.tight_layout()
    plt.savefig("leader_policy_heatmaps.png", dpi=150, bbox_inches="tight")
    print("Saved leader policy heatmaps: leader_policy_heatmaps.png")

    # Consistency check: actor vs value-induced argmin at σ₂=0 for a few states
    def grid_argmin_gV_joint(x_val: float, sigma1: float = 2.0, theta1: float = 5.0):
        T2_grid = torch.linspace(system.T2_min, system.T2_max, 41)  # coarse grid
        theta2_grid = torch.linspace(system.u2_min, system.u2_max, 41)
        best = None
        for T2 in T2_grid:
            for theta2 in theta2_grid:
                chi = torch.tensor([[x_val, sigma1, theta1, 0.0, theta2]], dtype=torch.float32)
                chi_next = chi.clone()
                chi_next[0, 3] = T2
                chi_next[0, 4] = theta2
                g2 = costs.trigger_cost_adversary(T2, x=chi[:, 0])
                val = networks.follower_value(chi_next)
                total = (g2 + val).item()
                if best is None or total < best[0]:
                    best = (total, T2.item(), theta2.item())
        return best

    print("\nActor vs grid argmin of g₂+V₂ at σ₂=0 (joint over T₂, θ₂):")
    for x_val in [2.0, 5.0, 8.0]:
        chi = torch.tensor([[x_val, 2.0, 5.0, 0.0, 4.0]], dtype=torch.float32)
        T2_actor, th2_actor = networks.follower_policy(chi)
        total_best, T2_best, th2_best = grid_argmin_gV_joint(x_val)
        print(f"  x={x_val:4.1f}: actor T₂={T2_actor.item():.3f}, θ₂={th2_actor.item():.3f} | grid argmin T₂={T2_best:.3f}, θ₂={th2_best:.3f} (g₂+V₂={total_best:.2f})")


if __name__ == "__main__":
    run_test()
