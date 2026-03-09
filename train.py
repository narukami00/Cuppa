"""
train.py — Train an RL Agent with Curriculum Learning
======================================================

The agent starts on EASY difficulty and auto-graduates to harder levels
once it achieves a target win rate. This is called "curriculum learning".

Usage:
  python train.py                           # Full curriculum (easy → hard)
  python train.py --difficulty easy          # Train on easy only
  python train.py --difficulty hard          # Train on hard only
  python train.py --render                  # Watch live during training
  python train.py --fresh                   # Start from scratch
  python train.py --timesteps 2000000       # Train for 2M steps per phase
"""

import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

import pygame
pygame.init()
pygame.display.set_mode((1, 1))

from cuphead_env import CupheadEnv, DIFFICULTIES


def make_env(seed=42, render_mode=None, difficulty="easy"):
    def _init():
        env = CupheadEnv(render_mode=render_mode, seed=seed, difficulty=difficulty)
        env = Monitor(env)
        return env
    return _init


class CurriculumCallback(BaseCallback):
    """
    Tracks win rate, prints stats, and writes CSV log for live plotting.
    """
    def __init__(self, print_freq=5000, graduation_winrate=0.3, 
                 log_file="logs/training_live.csv", verbose=1):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.graduation_winrate = graduation_winrate
        self.episode_rewards = []
        self.recent_win_history = []
        self.wins = 0
        self.losses = 0
        self.should_graduate = False
        self.log_file = log_file
        
        # Create/overwrite CSV log with header
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, 'w') as f:
            f.write("timestep,avg_reward,win_rate,wins,losses,episodes\n")
        
    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                # Use explicit 'won' flag (survives VecEnv auto-reset)
                won = info.get("won", False)
                self.recent_win_history.append(won)
                if won:
                    self.wins += 1
                else:
                    self.losses += 1
        
        if self.num_timesteps % self.print_freq < self.locals.get("n_envs", 1):
            if self.episode_rewards:
                avg_reward = sum(self.episode_rewards[-50:]) / min(50, len(self.episode_rewards))
                total_eps = self.wins + self.losses
                win_rate = (self.wins / total_eps) if total_eps > 0 else 0
                
                # Check last 100 episodes for graduation
                recent_total = min(100, total_eps)
                if recent_total >= 50:
                    recent_wins = sum(1 for w in self.recent_win_history[-100:] if w)
                    recent_wr = recent_wins / recent_total
                else:
                    recent_wr = 0
                
                status = "🎓 READY TO GRADUATE!" if recent_wr >= self.graduation_winrate else ""
                print(f"\n📊 Step {self.num_timesteps:,} | "
                      f"Episodes: {total_eps} | "
                      f"Win Rate: {win_rate*100:.1f}% ({self.wins}W/{self.losses}L) | "
                      f"Avg Reward (50ep): {avg_reward:.1f} {status}")
                
                # Write to CSV for live plotting
                with open(self.log_file, 'a') as f:
                    f.write(f"{self.num_timesteps},{avg_reward:.2f},{win_rate:.4f},"
                            f"{self.wins},{self.losses},{total_eps}\n")
                
                if recent_wr >= self.graduation_winrate and total_eps >= 100:
                    self.should_graduate = True
        
        return True
    
    def reset_stats(self):
        self.episode_rewards = []
        self.recent_win_history = []
        self.wins = 0
        self.losses = 0
        self.should_graduate = False


def create_model(env, tensorboard_log="./logs/"):
    """Create a fresh PPO model with tuned hyperparameters."""
    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=tensorboard_log,
    )


def train_single_difficulty(difficulty, total_timesteps, render, fresh):
    """Train on a single difficulty level."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    n_envs = 1 if render else 4
    render_mode = "human" if render else None
    
    env = make_vec_env(make_env(seed=42, render_mode=render_mode, difficulty=difficulty), n_envs=n_envs)
    
    model_path = f"models/cuphead_{difficulty}_latest.zip"
    fallback_path = "models/cuphead_ppo_latest.zip"
    
    if not fresh and os.path.exists(model_path):
        try:
            print(f"📂 Resuming {difficulty.upper()} model from checkpoint...")
            model = PPO.load(model_path.replace('.zip', ''), env=env)
        except ValueError:
            print(f"⚠️  Old model incompatible (action space changed). Trying fallback...")
            if os.path.exists(fallback_path):
                try:
                    model = PPO.load(fallback_path.replace('.zip', ''), env=env)
                    print(f"📂 Loaded from latest curriculum model instead.")
                except ValueError:
                    print(f"🆕 All old models incompatible. Creating fresh model.")
                    model = create_model(env)
            else:
                print(f"🆕 Creating fresh model.")
                model = create_model(env)
    elif not fresh and os.path.exists(fallback_path):
        try:
            print(f"📂 Loading from latest curriculum model (cuphead_ppo_latest)...")
            model = PPO.load(fallback_path.replace('.zip', ''), env=env)
        except ValueError:
            print(f"🆕 Old model incompatible. Creating fresh model.")
            model = create_model(env)
    else:
        print(f"🆕 Creating new model for {difficulty.upper()} difficulty...")
        model = create_model(env)
    
    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // n_envs, 1),
        save_path="./models/",
        name_prefix=f"cuphead_{difficulty}",
    )
    stats_cb = CurriculumCallback(print_freq=5000)
    
    desc = DIFFICULTIES[difficulty]["description"]
    print(f"\n{'='*60}")
    print(f"  🏋️ Training [{difficulty.upper()}]: {desc}")
    print(f"  Timesteps: {total_timesteps:,} | Envs: {n_envs}")
    print(f"{'='*60}\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, stats_cb],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⏸️  Training interrupted! Saving...")
    
    model.save(model_path.replace('.zip', ''))
    model.save("models/cuphead_ppo_latest")
    print(f"\n✅ Saved to {model_path}")
    print(f"   Wins: {stats_cb.wins} | Losses: {stats_cb.losses}")
    
    env.close()
    return stats_cb


def train_curriculum(timesteps_per_phase, render, fresh):
    """
    Full curriculum training: easy → medium → medium_hard → pre_hard → hard.
    Smooth 5-phase progression with smaller jumps between each level.
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    phases = ["easy", "medium", "medium_hard", "pre_hard", "hard"]
    
    print(f"\n{'='*60}")
    print(f"  📚 CURRICULUM LEARNING (5 phases)")
    print(f"  EASY → MEDIUM → MEDIUM_HARD → PRE_HARD → HARD")
    print(f"  Steps per phase: {timesteps_per_phase:,}")
    print(f"  Hard phase gets 2x steps for extra learning time")
    print(f"{'='*60}\n")
    
    n_envs = 1 if render else 4
    render_mode = "human" if render else None
    model = None
    
    for phase_idx, difficulty in enumerate(phases):
        desc = DIFFICULTIES[difficulty]["description"]
        # Give hard mode double the training time
        phase_steps = timesteps_per_phase * 2 if difficulty == "hard" else timesteps_per_phase
        
        print(f"\n{'─'*60}")
        print(f"  📖 PHASE {phase_idx+1}/{len(phases)}: {difficulty.upper()}")
        print(f"     {desc}")
        print(f"     Steps: {phase_steps:,}")
        print(f"{'─'*60}\n")
        
        env = make_vec_env(
            make_env(seed=42, render_mode=render_mode, difficulty=difficulty), 
            n_envs=n_envs
        )
        
        model_path = f"models/cuphead_{difficulty}_latest"
        
        if model is None:
            if not fresh and os.path.exists(model_path + ".zip"):
                print(f"📂 Resuming from {difficulty} checkpoint...")
                model = PPO.load(model_path, env=env)
            else:
                model = create_model(env)
        else:
            # Transfer model from previous phase to new env
            model.set_env(env)
        
        checkpoint_cb = CheckpointCallback(
            save_freq=max(10_000 // n_envs, 1),
            save_path="./models/",
            name_prefix=f"cuphead_{difficulty}",
        )
        stats_cb = CurriculumCallback(
            print_freq=5000, 
            graduation_winrate=0.3
        )
        
        try:
            model.learn(
                total_timesteps=phase_steps,
                callback=[checkpoint_cb, stats_cb],
                progress_bar=True,
            )
        except KeyboardInterrupt:
            print("\n⏸️  Interrupted! Saving progress...")
            model.save(model_path)
            model.save("models/cuphead_ppo_latest")
            env.close()
            return
        
        model.save(model_path)
        model.save("models/cuphead_ppo_latest")
        
        total = stats_cb.wins + stats_cb.losses
        wr = stats_cb.wins / total * 100 if total > 0 else 0
        print(f"\n  ✅ Phase {phase_idx+1}/{len(phases)} complete!")
        print(f"     Episodes: {total} | Win Rate: {wr:.1f}% ({stats_cb.wins}W/{stats_cb.losses}L)")
        
        env.close()
        
        if difficulty == "hard":
            break
    
    print(f"\n{'='*60}")
    print(f"  � CURRICULUM TRAINING COMPLETE!")
    print(f"     Model saved to: models/cuphead_ppo_latest.zip")
    print(f"     Watch it play: python play_trained.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for Cuphead")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Training timesteps per difficulty phase (default: 1M)")
    parser.add_argument("--difficulty", type=str, default=None,
                        choices=["easy", "medium", "medium_hard", "pre_hard", "hard", "nightmare"],
                        help="Train on a specific difficulty only (skip curriculum)")
    parser.add_argument("--fresh", action="store_true",
                        help="Start fresh (ignore checkpoints)")
    parser.add_argument("--render", action="store_true",
                        help="Show game window during training")
    args = parser.parse_args()
    
    if args.difficulty:
        # Single difficulty mode
        train_single_difficulty(
            difficulty=args.difficulty,
            total_timesteps=args.timesteps,
            render=args.render,
            fresh=args.fresh,
        )
    else:
        # Full curriculum: easy → medium → hard
        train_curriculum(
            timesteps_per_phase=args.timesteps,
            render=args.render,
            fresh=args.fresh,
        )
