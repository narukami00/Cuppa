"""
play_trained.py — Watch the Trained Agent Play!
================================================

Usage:
  python play_trained.py                                    # Latest model, easy mode
  python play_trained.py --difficulty hard                   # Test on hard
  python play_trained.py --model models/cuphead_easy_latest.zip  # Specific model
  python play_trained.py --episodes 10                       # Watch 10 episodes
"""

import argparse
import os
import pygame
import time

pygame.init()
pygame.display.set_mode((1, 1))

from stable_baselines3 import PPO
from cuphead_env import CupheadEnv, DIFFICULTIES
from config import *


def play(model_path="models/cuphead_ppo_latest.zip", num_episodes=3, difficulty="easy"):
    if not os.path.exists(model_path):
        # Try difficulty-specific model
        alt_path = f"models/cuphead_{difficulty}_latest.zip"
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            print(f"❌ No model found at '{model_path}'")
            print("Train first with: python train.py --fresh")
            return
    
    print(f"Loading model: {model_path}")
    model = PPO.load(model_path)
    
    desc = DIFFICULTIES[difficulty]["description"]
    env = CupheadEnv(render_mode="human", seed=42, difficulty=difficulty)
    
    print(f"\n🎮 Difficulty: {difficulty.upper()} ({desc})")
    print(f"   Watching {num_episodes} episodes. ESC to quit.\n")
    
    wins = 0
    for episode in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        
        print(f"--- Episode {episode + 1}/{num_episodes} ---")
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    env.close()
                    return
        
        won = info.get("won", False)
        if won:
            wins += 1
        result = "🏆 WON!" if won else "💀 LOST"
        print(f"  {result} | Steps: {steps} | Reward: {total_reward:.1f}")
        print(f"  Boss HP: {info.get('boss_hp', '?')} | Player HP: {info.get('player_hp', '?')}")
        
        time.sleep(1)
    
    print(f"\nResults: {wins}/{num_episodes} wins ({wins/num_episodes*100:.0f}%)")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch trained agent play")
    parser.add_argument("--model", type=str, default="models/cuphead_ppo_latest.zip")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--difficulty", type=str, default="easy",
                        choices=["easy", "medium", "medium_hard", "pre_hard", "hard", "nightmare"])
    args = parser.parse_args()
    
    play(model_path=args.model, num_episodes=args.episodes, difficulty=args.difficulty)
