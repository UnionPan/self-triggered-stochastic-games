"""
Train pursuer using Stable-Baselines3 PPO
"""

import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from pursuit_evasion_env import PursuitEvasionEnv


class ProgressCallback(BaseCallback):
    """Callback to log training progress"""
    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_distances = []
        self.episode_num_triggers = []
        self.episode_caught = []

    def _on_step(self) -> bool:
        # Log episode info
        if len(self.locals['infos']) > 0:
            info = self.locals['infos'][0]
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])

                # Custom metrics from environment
                if 'distance' in info:
                    self.episode_distances.append(info['distance'])
                if 'num_triggers' in info:
                    self.episode_num_triggers.append(info['num_triggers'])
                # Infer if caught: reward > 0 means got the +200 bonus
                caught = info['episode']['r'] > 0
                self.episode_caught.append(caught)

                if len(self.episode_rewards) % 10 == 0:
                    avg_reward = sum(self.episode_rewards[-10:]) / min(10, len(self.episode_rewards))
                    avg_dist = sum(self.episode_distances[-10:]) / min(10, len(self.episode_distances)) if self.episode_distances else 0
                    avg_triggers = sum(self.episode_num_triggers[-10:]) / min(10, len(self.episode_num_triggers)) if self.episode_num_triggers else 0
                    catch_rate = sum(self.episode_caught[-10:]) / min(10, len(self.episode_caught)) if self.episode_caught else 0
                    print(f"Episodes: {len(self.episode_rewards)}, "
                          f"Reward: {avg_reward:.1f}, "
                          f"Dist: {avg_dist:.2f}, "
                          f"Trigs: {avg_triggers:.1f}, "
                          f"Catch: {catch_rate:.1%}, "
                          f"Steps: {self.num_timesteps}")

        return True


def main():
    parser = argparse.ArgumentParser(description="Train pursuer with SB3 PPO")
    parser.add_argument("--total_timesteps", type=int, default=500000,
                       help="Total training timesteps")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048,
                       help="Steps per rollout")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Minibatch size")
    parser.add_argument("--n_epochs", type=int, default=10,
                       help="PPO epochs per update")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
    parser.add_argument("--max_time", type=float, default=12.0,
                       help="Episode max time")
    parser.add_argument("--trigger_cost", type=float, default=3.0,
                       help="Trigger cost")
    args = parser.parse_args()

    # Create environment
    env = PursuitEvasionEnv(
        device=args.device,
        max_time=args.max_time,
        trigger_cost=args.trigger_cost
    )

    print("="*70)
    print("TRAINING PURSUER WITH STABLE-BASELINES3 PPO")
    print("="*70)
    print(f"Device: {args.device}")
    print(f"Total timesteps: {args.total_timesteps}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Episode max time: {args.max_time}s")
    print(f"Trigger cost: {args.trigger_cost}\n")

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        device='cpu'  # SB3 PPO works better on CPU for MLP policies
    )

    # Train
    callback = ProgressCallback()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback,
        progress_bar=False
    )

    # Save
    model.save("pursuit_results/pursuer_ppo_sb3")
    print("\n✓ Saved PPO model to pursuit_results/pursuer_ppo_sb3.zip")


if __name__ == "__main__":
    main()
