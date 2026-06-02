# Adversarial Buffer Control: Self-Triggered Stackelberg Game

Implementation of the case study from Section 5 of the IFAC paper:

**"On Self-Triggered Two-Player Stochastic Games in Continuous-Time"**
*Yunian Pan and Quanyan Zhu, New York University*

## Overview

This implementation demonstrates **self-triggered control in a two-player stochastic game** where:
- **Defender** (Player 1) maintains a cyber-physical buffer (e.g., server resources)
- **Adversary** (Player 2) attempts to deplete it (e.g., DoS attack)
- Both players decide **when** to observe and **what** controls to apply
- Uses **Stackelberg (leader-follower)** information structure for tractability

### System Dynamics

```
ẋ(t) = -δx(t) + u₁(t) - u₂(t)
```

- `x(t)`: Buffer level (state)
- `u₁ ∈ [0, 10]`: Defender's replenishment rate
- `u₂ ∈ [0, 8]`: Adversary's depletion rate
- `δ = 0.5`: Natural decay

### Augmented State Space

The game is lifted to **χ = (x, σ₁, θ₁, σ₂, θ₂)** where:
- `σᵢ`: Residual time until player i's next trigger (clock)
- `θᵢ`: Player i's held control parameter

### Cost Functionals

**Defender:**
```
r₁(x, u₁) = (x - x_ref)² + 0.1u₁²
g₁(T₁) = 2.0 - 0.5T₁
```

**Adversary:**
```
r₂(x, u₂) = -(x - x_ref)² + 0.1u₂²
g₂(T₂) = 1.0 - 0.2T₂
```

## Implementation Structure

```
algorithm/
├── system_dynamics.py      # Buffer system dynamics and augmented state
├── cost_functions.py        # Running costs r_i and trigger costs g_i
├── neural_networks.py       # Policy and value function approximators
├── bellman_operator.py      # Follower's Bellman operator and value iteration
├── stackelberg_solver.py    # Bi-level optimization (Stackelberg equilibrium)
├── simulation.py            # Closed-loop simulation and visualization
├── main.py                  # Main entry point
└── README.md               # This file
```

## Installation

```bash
pip install torch numpy matplotlib seaborn
```

Or use the requirements file:
```bash
cd algorithm
pip install -r requirements.txt
```

## Usage

### Basic Run

```bash
python main.py
```

This will:
1. Train the Stackelberg equilibrium (100 iterations)
2. Simulate closed-loop trajectories
3. Compare against periodic baseline
4. Generate visualizations in `results/`

### Custom Parameters

```bash
python main.py \
  --num_iters 200 \
  --inner_iters 30 \
  --batch_size 512 \
  --hidden_dim 128 \
  --x0 2.0 \
  --T_horizon 50.0 \
  --cuda \
  --show_plots
```

### Key Arguments

- `--num_iters`: Outer (leader) optimization iterations (default: 100)
- `--inner_iters`: Value iteration steps per outer iteration (default: 20)
- `--batch_size`: Number of state samples for training (default: 256)
- `--hidden_dim`: Neural network hidden layer width (default: 64)
- `--x0`: Initial buffer state (default: 3.0)
- `--T_horizon`: Simulation time horizon (default: 30.0s)
- `--cuda`: Use GPU if available
- `--show_plots`: Display interactive plots

## Algorithm Details

### Stackelberg Formulation

1. **Leader (Defender)** commits to policy `π₁(χ) → (T₁, θ₁)`
2. **Follower (Adversary)** observes and best-responds with `π₂*(χ; π₁)`

### Bi-Level Optimization

**Outer Loop (Leader):**
```
min_{π₁} J₁(π₁, π₂*(π₁))
```

**Inner Loop (Follower):**
```
V₂* = 𝔖_{π₁}[V₂*]  (fixed-point via value iteration)
π₂* = argmin_{T₂,θ₂} {g₂(T₂) + V₂*(χ⁺)}
```

### Neural Network Architecture

- **2 hidden layers, 64 neurons, ReLU** (as per paper Section 5.2)
- Leader policy: `π₁(χ) → (T₁, θ₁)`
- Follower policy: `π₂(χ) → (T₂, θ₂)`
- Follower value: `V₂(χ)`

## Expected Results

### Performance Gain

The Stackelberg strategy should achieve approximately **15-20% cost reduction** compared to periodic baseline.

### Timing Exploitation

The trained policy exhibits **timing exploitation**:

1. **Lock-in Phase:** When adversary clock `σ₂` is large (adversary committed), defender selects precise controls to stabilize efficiently
2. **Vulnerability Phase:** As `σ₂ → 0` (adversary about to update), defender becomes conservative and may shorten dwell time

### Visualizations

The code generates:
- `training_history.png`: Convergence of leader cost and Bellman residual
- `trajectory_comparison.png`:
  - State trajectory `x(t)`
  - Control inputs `u₁(t), u₂(t)`
  - Clock evolution `σ₁(t), σ₂(t)`
  - Trigger events (vertical lines)

## Theoretical Background

### Theorem 2 (Contraction)

For fixed leader policy `π₁`, the follower's Bellman operator `𝔖_{π₁}` is a **contraction mapping** with modulus `β = e^(-γT_min)`, guaranteeing:
- Unique value function `V₂*(χ; π₁)`
- Geometric convergence of value iteration

### Proposition 2 (Implicit Differentiation)

The leader's gradient is computed via implicit differentiation:

```
∇_ξ J₁ = ∂J₁/∂ξ + ∂J₁/∂ω (I - ∂_ω 𝔖)^(-1) ∂_ξ 𝔖
```

where `ω` are follower value parameters and `ξ` are leader policy parameters.

## References

Paper: "On Self-Triggered Two-Player Stochastic Games in Continuous-Time"
Authors: Yunian Pan, Quanyan Zhu
Institution: New York University

Key concepts:
- Self-triggered control
- Stackelberg games
- Piecewise Deterministic Markov Processes (PDMPs)
- Approximate Dynamic Programming (ADP)
- Quasi-Variational Inequalities (QVI)

## License

This implementation is for educational and research purposes.
