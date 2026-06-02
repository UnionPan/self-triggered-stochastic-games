"""
Load Trained Models and Run Simulation
=======================================
Load previously trained Stackelberg policies and run simulations.
"""

import torch
import argparse
import matplotlib.pyplot as plt

from system_dynamics import BufferSystem
from cost_functions import CostFunctions
from neural_networks import StackelbergNetworks
from simulation import Simulator, plot_results


def main(args):
    """Load models and simulate"""

    print("="*70)
    print("LOADING TRAINED MODELS AND SIMULATING")
    print("="*70)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    print(f"\nUsing device: {device}")

    # Setup system
    system = BufferSystem(delta=0.5, x_ref=5.0)
    costs = CostFunctions(x_ref=5.0, gamma=0.1)

    # Create networks with same architecture as training
    print(f"\nInitializing networks (hidden_dim={args.hidden_dim})...")
    networks = StackelbergNetworks(
        leader_hidden=args.hidden_dim,
        follower_hidden=args.hidden_dim,
        T1_bounds=(system.T1_min, system.T1_max),
        T2_bounds=(system.T2_min, system.T2_max),
        theta1_bounds=(system.u1_min, system.u1_max),
        theta2_bounds=(system.u2_min, system.u2_max),
    )
    networks.leader_policy.to(device)
    networks.follower.to(device)

    # Load trained models
    print(f"Loading models from {args.model_dir}/...")
    networks.leader_policy.load_state_dict(
        torch.load(f"{args.model_dir}/leader_policy.pt", map_location=device))

    # Load entire follower module (includes param_encoder, policy_net, value_net)
    networks.follower.load_state_dict(
        torch.load(f"{args.model_dir}/follower.pt", map_location=device))
    print("✓ Models loaded successfully (including param_encoder)")

    # Set to evaluation mode
    networks.leader_policy.eval()
    networks.follower.policy_net.eval()
    networks.follower.value_net.eval()

    # Run simulation
    print(f"\nSimulating with initial state x₀={args.x0}, horizon={args.T_horizon}s...")
    simulator = Simulator(system, costs, networks, dt=0.01)
    trajectory = simulator.simulate(
        x0=args.x0,
        T_horizon=args.T_horizon,
        max_triggers=200
    )

    # Compute costs
    cost_defender = simulator.compute_cost(trajectory, player=1)
    cost_adversary = simulator.compute_cost(trajectory, player=2)

    # Results
    print("\n" + "="*70)
    print("SIMULATION RESULTS")
    print("="*70)
    print(f"\n  Initial state: x₀ = {args.x0}")
    print(f"  Time horizon: T = {args.T_horizon}s")
    print(f"  Final state: x(T) = {trajectory['states'][-1]:.3f}")
    print(f"\n  Defender triggers: {len(trajectory['trigger_times_1'])}")
    print(f"  Adversary triggers: {len(trajectory['trigger_times_2'])}")
    print(f"\n  Defender cost J₁ = {cost_defender:.4f}")
    print(f"  Adversary cost J₂ = {cost_adversary:.4f}")

    # Compute average periods
    if len(trajectory['trigger_times_1']) > 1:
        avg_T1 = sum(trajectory['trigger_T1']) / len(trajectory['trigger_T1'])
        print(f"\n  Average defender period: {avg_T1:.3f}s")
    if len(trajectory['trigger_times_2']) > 1:
        avg_T2 = sum(trajectory['trigger_T2']) / len(trajectory['trigger_T2'])
        print(f"  Average adversary period: {avg_T2:.3f}s")

    # Visualization
    if args.plot:
        print("\nGenerating visualization...")
        fig = plot_results(trajectory, save_path=args.save_path)
        if args.show:
            plt.show()
        print(f"  Plot saved to: {args.save_path}")

    print("\n" + "="*70)
    print("DONE")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load trained models and run simulation"
    )

    # Model loading
    parser.add_argument('--model_dir', type=str, default='results/models',
                        help='Directory containing trained models (default: results/models)')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden layer width (must match training, default: 64)')

    # Simulation
    parser.add_argument('--x0', type=float, default=2.0,
                        help='Initial state (default: 2.0)')
    parser.add_argument('--T_horizon', type=float, default=30.0,
                        help='Simulation horizon (default: 30.0)')

    # Output
    parser.add_argument('--plot', action='store_true', default=True,
                        help='Generate visualization')
    parser.add_argument('--show', action='store_true',
                        help='Display plot interactively')
    parser.add_argument('--save_path', type=str, default='loaded_simulation.png',
                        help='Path to save plot (default: loaded_simulation.png)')

    # Device
    parser.add_argument('--cuda', action='store_true',
                        help='Use CUDA if available')

    args = parser.parse_args()

    main(args)
