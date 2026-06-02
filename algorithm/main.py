"""
Main Entry Point for Adversarial Buffer Control Case Study
===========================================================
Implements the case study from Section 5 of the IFAC paper:
"On Self-Triggered Two-Player Stochastic Games in Continuous-Time"

This script:
1. Initializes the buffer control system
2. Trains the Stackelberg equilibrium via bi-level optimization
3. Simulates closed-loop trajectories
4. Compares against periodic baseline
5. Generates visualizations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

from system_dynamics import BufferSystem, AugmentedState
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks
from stackelberg_solver import StackelbergSolver
from simulation import Simulator, PeriodicBaseline, plot_results, plot_training_history


def main(args):
    """Run the full case study"""

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    print(f"Using device: {device}")

    # =========================================================================
    # 1. System Setup (Section 5.1)
    # =========================================================================
    print("\n" + "="*70)
    print("ADVERSARIAL BUFFER CONTROL - STACKELBERG SELF-TRIGGERED GAME")
    print("="*70)

    print("\nSystem Parameters:")
    system = BufferSystem(delta=0.5, x_ref=5.0)
    print(f"  Dynamics: ẋ = -δx + u₁ - u₂")
    print(f"  Decay rate δ = {system.delta}")
    print(f"  Reference state x_ref = {system.x_ref}")
    print(f"  Defender control: u₁ ∈ [{system.u1_min}, {system.u1_max}]")
    print(f"  Adversary control: u₂ ∈ [{system.u2_min}, {system.u2_max}]")
    print(f"  Dwell times: T₁ ∈ [{system.T1_min}, {system.T1_max}], "
          f"T₂ ∈ [{system.T2_min}, {system.T2_max}]")

    print("\nCost Parameters:")
    costs = CostFunctions(
        x_ref=5.0,
        alpha1=0.1,
        alpha2=0.5,     # moderate control penalty
        K1=2.0,
        lambda1=-0.5,
        K2=1.0,
        lambda2=-0.1,   # mild reward for waiting
        beta1=0.0,      # no state-dependent urgency for defender
        beta2=1.0,      # mild state-dependent urgency for adversary
        eta1=0.0,       # no nonlinear timing penalties
        eta2=0.0,
        gamma=0.1
    )
    print(f"  Defender: r₁ = (x - {costs.x_ref})² + {costs.alpha1}u₁², "
          f"g₁ = {costs.K1} + {costs.lambda1}T₁")
    print(f"  Adversary: r₂ = -(x - {costs.x_ref})² + {costs.alpha2}u₂², "
          f"g₂ = {costs.K2} + {costs.lambda2}T₂")
    print(f"  Discount rate γ = {costs.gamma}")

    # =========================================================================
    # 2. Neural Network Initialization (Section 5.2)
    # =========================================================================
    print("\nNeural Network Architecture:")
    networks = StackelbergNetworks(
        leader_hidden=args.hidden_dim,
        follower_hidden=args.hidden_dim,
        T1_bounds=(system.T1_min, system.T1_max),
        T2_bounds=(system.T2_min, system.T2_max),
        theta1_bounds=(system.u1_min, system.u1_max),
        theta2_bounds=(system.u2_min, system.u2_max)
    )
    networks.leader_policy.to(device)
    networks.follower.to(device)

    leader_params = sum(p.numel() for p in networks.leader_policy.parameters())
    follower_params = sum(p.numel() for p in networks.follower.parameters())
    print(f"  Leader: 3D → {args.hidden_dim} → 2 ({leader_params} params)")
    print(f"  Follower: conditioned on leader ({follower_params} params)")
    print(f"  Total parameters: {leader_params + follower_params:,}")

    # =========================================================================
    # 3. Stackelberg Training (Sections 4.3)
    # =========================================================================
    print("\n" + "-"*70)
    print("TRAINING STACKELBERG EQUILIBRIUM")
    print("-"*70)

    solver = StackelbergSolver(
        system=system,
        costs=costs,
        networks=networks,
        lr_leader=args.lr_leader,
        lr_follower=args.lr_follower,
        inner_iterations=args.inner_iters,
        num_state_samples=args.batch_size,
        num_grid_samples=args.grid_samples,
        num_trajectories=max(8, args.batch_size // 16),  # Scale with batch size
        dt=args.dt
    )

    print(f"\nTraining Configuration:")
    print(f"  Outer iterations: {args.num_iters}")
    print(f"  Inner VI steps: {args.inner_iters}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Leader LR: {args.lr_leader}")
    print(f"  Follower LR: {args.lr_follower}")

    print("\nTraining progress:")
    history = solver.train(
        num_outer_iterations=args.num_iters,
        inner_iterations_per_outer=args.inner_iters,
        verbose=True,
        verbose_inner=args.verbose_inner,
        save_freq=args.save_freq,
        save_dir=args.output_dir if args.save_checkpoints else None
    )

    # Save training history plot
    os.makedirs(args.output_dir, exist_ok=True)
    plot_training_history(history, save_path=f"{args.output_dir}/training_history.png")

    # Save final models
    solver.save_models(f"{args.output_dir}/models")

    # =========================================================================
    # 4. Simulation and Evaluation (Section 5.2)
    # =========================================================================
    print("\n" + "-"*70)
    print("CLOSED-LOOP SIMULATION")
    print("-"*70)

    simulator = Simulator(system, costs, networks, dt=args.dt)

    print(f"\nSimulating Stackelberg equilibrium...")
    trajectory_stackelberg = simulator.simulate(
        x0=args.x0,
        T_horizon=args.T_horizon,
        max_triggers=200
    )

    cost_defender_stack = simulator.compute_cost(trajectory_stackelberg, player=1)
    cost_adversary_stack = simulator.compute_cost(trajectory_stackelberg, player=2)

    print(f"  Initial state: x₀ = {args.x0}")
    print(f"  Horizon: T = {args.T_horizon}s")
    print(f"  Defender triggers: {len(trajectory_stackelberg['trigger_times_1'])}")
    print(f"  Adversary triggers: {len(trajectory_stackelberg['trigger_times_2'])}")
    print(f"  Defender cost J₁ = {cost_defender_stack:.4f}")
    print(f"  Adversary cost J₂ = {cost_adversary_stack:.4f}")

    # =========================================================================
    # 5. Baseline Comparison
    # =========================================================================
    print(f"\nSimulating periodic baseline...")
    baseline = PeriodicBaseline(system, costs, T1_periodic=2.0, T2_periodic=2.0)
    trajectory_baseline = baseline.simulate(x0=args.x0, T_horizon=args.T_horizon)

    # Compute baseline cost (approximate)
    times_base = trajectory_baseline['times']
    states_base = trajectory_baseline['states']
    u1_base = trajectory_baseline['u1_seq']

    running_costs_base = costs.running_cost_defender(
        torch.tensor(states_base), torch.tensor(u1_base)
    ).numpy()
    dt_base = np.diff(times_base)
    discount_base = np.exp(-costs.gamma * times_base)
    integrand_base = 0.5 * (running_costs_base[:-1] * discount_base[:-1] +
                            running_costs_base[1:] * discount_base[1:])
    running_total_base = np.sum(integrand_base * dt_base)

    num_triggers_base = len(trajectory_baseline['trigger_times_1'])
    trigger_total_base = num_triggers_base * costs.K1 * np.mean(
        np.exp(-costs.gamma * trajectory_baseline['trigger_times_1'])
    )
    cost_defender_base = running_total_base + trigger_total_base

    print(f"  Defender triggers: {num_triggers_base}")
    print(f"  Adversary triggers: {len(trajectory_baseline['trigger_times_2'])}")
    print(f"  Defender cost J₁ = {cost_defender_base:.4f}")

    # =========================================================================
    # 6. Performance Comparison
    # =========================================================================
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)

    improvement = (cost_defender_base - cost_defender_stack) / cost_defender_base * 100

    print(f"\n  Stackelberg Defender Cost: {cost_defender_stack:.4f}")
    print(f"  Periodic Defender Cost:    {cost_defender_base:.4f}")
    print(f"  → Cost Reduction:          {improvement:.2f}%")

    if improvement > 0:
        print(f"\n  ✓ Stackelberg strategy OUTPERFORMS periodic baseline!")
    else:
        print(f"\n  ✗ Periodic baseline is better (may need more training)")

    # =========================================================================
    # 7. Visualization
    # =========================================================================
    print("\n" + "-"*70)
    print("GENERATING VISUALIZATIONS")
    print("-"*70)

    plot_results(
        trajectory_stackelberg,
        trajectory_baseline,
        save_path=f"{args.output_dir}/trajectory_comparison.png"
    )
    print(f"\n  Saved: {args.output_dir}/trajectory_comparison.png")
    print(f"  Saved: {args.output_dir}/training_history.png")

    # =========================================================================
    # 8. Key Insights (Section 5.2)
    # =========================================================================
    print("\n" + "="*70)
    print("KEY INSIGHTS FROM SIMULATION")
    print("="*70)

    avg_T1 = np.mean(np.diff(trajectory_stackelberg['trigger_times_1']))
    avg_T2 = np.mean(np.diff(trajectory_stackelberg['trigger_times_2']))

    print(f"\nTiming Behavior:")
    print(f"  Average defender period: {avg_T1:.3f}s (adaptive)")
    print(f"  Average adversary period: {avg_T2:.3f}s (adaptive)")
    print(f"  Periodic baseline: 2.0s (fixed)")

    print(f"\nExploitation of Commitment:")
    print(f"  When adversary clock σ₂ is large (locked in), defender can")
    print(f"  select precise controls to stabilize efficiently.")
    print(f"  As σ₂ → 0 (adversary about to update), defender becomes")
    print(f"  conservative and may shorten dwell time T₁.")

    print("\n" + "="*70)
    print("SIMULATION COMPLETE")
    print("="*70 + "\n")

    # Show plots if requested
    if args.show_plots:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adversarial Buffer Control - Self-Triggered Stackelberg Game"
    )

    # System parameters
    parser.add_argument('--x0', type=float, default=3.0,
                        help='Initial state (default: 3.0)')
    parser.add_argument('--T_horizon', type=float, default=30.0,
                        help='Simulation horizon (default: 30.0)')

    # Training parameters
    parser.add_argument('--num_iters', type=int, default=100,
                        help='Number of outer iterations (default: 100)')
    parser.add_argument('--inner_iters', type=int, default=20,
                        help='VI steps per outer iteration (default: 20)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for state sampling (default: 256)')
    parser.add_argument('--grid_samples', type=int, default=15,
                        help='Grid resolution for intervention operator (default: 15)')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden layer width (default: 64)')
    parser.add_argument('--eta', type=float, default=0.05,
                        help='Soft-min smoothing parameter (default: 0.05)')

    # Optimization
    parser.add_argument('--lr_leader', type=float, default=1e-3,
                        help='Leader learning rate (default: 1e-3)')
    parser.add_argument('--lr_follower', type=float, default=1e-3,
                        help='Follower learning rate (default: 1e-3)')

    # Simulation
    parser.add_argument('--dt', type=float, default=0.01,
                        help='Integration time step (default: 0.01)')

    # Training control
    parser.add_argument('--verbose_inner', action='store_true',
                        help='Show inner loop (value iteration) progress')
    parser.add_argument('--save_checkpoints', action='store_true',
                        help='Save intermediate checkpoints during training')
    parser.add_argument('--save_freq', type=int, default=50,
                        help='Save checkpoint every N iterations (default: 50)')

    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--cuda', action='store_true',
                        help='Use CUDA if available')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for plots (default: results)')
    parser.add_argument('--show_plots', action='store_true',
                        help='Display plots interactively')

    args = parser.parse_args()

    main(args)
