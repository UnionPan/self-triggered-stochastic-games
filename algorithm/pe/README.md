# Pursuit-Evasion Self-Triggered Stochastic Game

This directory contains the implementation for training the **pursuer as follower** in a Stackelberg pursuit-evasion game.

## Scenario

- **Leader: Evader** uses fixed periodic LQ-Nash policy (T2=1.0 constant)
- **Follower: Pursuer** learns self-triggered policy (T1, u1) to minimize distance

## Core System Files

### relative_double_integrator.py
- Defines relative dynamics between pursuer and evader
- System dynamics: z = [px, py, vx, vy] = p - e (relative state)
- Implements running cost functions:
  - `running_cost_pursuer(z, u1)`: Pursuer wants to MINIMIZE distance (cost = +Q*||position||² + R*||control||²)
  - `running_cost_evader(z, u2)`: Evader wants to MAXIMIZE distance (cost = -Q*||position||² + R*||control||²)

### game_riccati.py
- Solves game Riccati equation for LQ-Nash equilibrium policies
- Uses stabilized Newton iteration with damping
- Returns optimal P matrix for Nash feedback controls

## Neural Network Architecture

### follower_networks_di.py
- `FollowerPolicyDI`: Neural network for (T, u) policy
  - Input: augmented state χ = [z(4), σ₁, σ₂, u₁(2), u₂(2)] (10D)
  - Output: trigger time T and control u (2D)
  - **Fixed**: Corrected tanh mapping to properly map [-1,1] to [a_min, a_max]
- `FollowerValueDI`: Neural network for value function V(χ)

## Bellman Operator

### bellman_operator_pursuer_di.py
- Bellman operator for **pursuer as follower** learning against evader leader
- Handles flow dynamics with running cost integration
- Evader (leader) acts with fixed periodic policy, no optimization
- Pursuer (follower) optimizes trigger time and control at interventions

## Trajectory Sampler

### trajectory_sampler_pursuer_di.py
- On-policy trajectory sampler for pursuer training
- Reversed roles: pursuer interventions tracked
- Initial positions sampled from [-6, 6] for better coverage
- **Fixed**: Corrected flow_states dimension from 9D to 10D

## Training Script

### train_pursuer_follower.py
- Trains **pursuer as follower** against evader leader
- Evader uses fixed periodic LQ-Nash policy (T2=1.0)
- Pursuer learns self-triggered timing (T1, u1) to minimize capture distance
- Actor-critic learning with Bellman operator
- **Fixed**: Corrected Nash control computation to use B1^T matrix
- Saves models to `pursuit_results/pursuer_policy_stackelberg.pt`

## Comparison and Demos

### compare_pursuer_strategies.py
- Compares two strategies from **same initial state**:
  1. **Nash baseline**: Both players use periodic sampling (T1=T2=1.0)
  2. **Stackelberg**: Pursuer uses learned self-triggered policy, evader periodic
- Generates comparison plots showing:
  - Relative trajectories
  - Distance vs time with trigger markers
  - Cumulative cost over time
  - Trigger count comparison

### pursuit_evasion.py
- Demo of LQ-Nash equilibrium policies
- Both players use analytical Nash controls
- Useful for validation and visualization of Nash baseline

## Results Directory

### pursuit_results/
Contains trained models and comparison plots:
- `pursuer_policy_stackelberg.pt` - Pursuer policy (self-triggered)
- `pursuer_value_stackelberg.pt` - Pursuer value function
- `pursuer_strategy_comparison.png` - Nash vs Stackelberg comparison

## Usage

### 1. Train Pursuer (Follower)
```bash
cd /home/union/Downloads/Self_TriggerStochasticGame/algorithm/pe
python train_pursuer_follower.py
```
Trains pursuer to minimize distance using self-triggered control against periodic evader.

### 2. Compare Strategies
```bash
python compare_pursuer_strategies.py
```
Compares Nash baseline (both periodic) vs Stackelberg (pursuer self-triggered).

### 3. Run Nash Demo
```bash
python pursuit_evasion.py
```
Demonstrates analytical LQ-Nash policies for both players.

## Key Concepts

- **Augmented State**: χ = [z(4), σ₁, σ₂, u₁(2), u₂(2)]
  - z: relative position and velocity [px, py, vx, vy]
  - σ₁, σ₂: time-to-trigger for pursuer and evader
  - u₁, u₂: held controls (zero-order hold)

- **Self-Triggered Control**: Player chooses both trigger time T and control u at each trigger event

- **Stackelberg Game**: Leader-follower hierarchy
  - Leader (evader): Uses fixed periodic policy, doesn't observe follower
  - Follower (pursuer): Learns optimal response knowing leader's policy

- **Zero-Order Hold**: Control chosen at trigger times, held constant until next trigger

## Recent Fixes

1. **Control Mapping** (follower_networks_di.py): Fixed tanh mapping from asymmetric range to correct [a_min, a_max]

2. **Nash Control Computation** (train_pursuer_follower.py): Fixed to use B1^T matrix to extract control dimensions (was computing full 4D state feedback instead of 2D control)

3. **Flow States Dimension** (trajectory_sampler_pursuer_di.py): Fixed dimension mismatch (9D → 10D) to match augmented state

4. **Running Cost Integration** (bellman_operator_pursuer_di.py): Correctly integrates running_cost_pursuer over flow intervals

## File Structure
```
pe/
├── README.md                              # This file
├── Core System
│   ├── relative_double_integrator.py     # Dynamics & costs
│   └── game_riccati.py                    # Nash equilibrium solver
├── Networks
│   └── follower_networks_di.py            # Policy & value networks (fixed)
├── Bellman Operator
│   └── bellman_operator_pursuer_di.py     # For pursuer learning
├── Trajectory Sampler
│   └── trajectory_sampler_pursuer_di.py   # Pursuer sampling (fixed)
├── Training Script
│   └── train_pursuer_follower.py          # Train pursuer (fixed)
├── Comparison & Demos
│   ├── compare_pursuer_strategies.py      # Nash vs Stackelberg
│   └── pursuit_evasion.py                 # Nash demo
└── pursuit_results/
    ├── pursuer_policy_stackelberg.pt      # Trained pursuer policy
    ├── pursuer_value_stackelberg.pt       # Trained pursuer value
    └── pursuer_strategy_comparison.png    # Comparison plot
```
