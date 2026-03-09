"""Debug: test current model AND raw env win detection."""
import pygame
pygame.init()
pygame.display.set_mode((1, 1))
import os
from stable_baselines3 import PPO
from cuphead_env import CupheadEnv

# Test 1: Does a random agent win on easy?
print("=== Test 1: Random agent on EASY ===")
env = CupheadEnv(difficulty="easy")
wins = 0
for ep in range(10):
    obs, _ = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = env.action_space.sample()
        action[3] = 1  # always shoot
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        done = term or trunc
    won = info.get("won", False)
    if won: wins += 1
    bhp = info["boss_hp"]
    print(f"  Ep {ep+1}: {'WON' if won else 'LOST'} | Reward: {total_reward:.1f} | Boss HP: {bhp}")
print(f"Random: {wins}/10 wins\n")
env.close()

# Test 2: Does the trained model win on easy?
model_path = "models/cuphead_ppo_latest.zip"
if os.path.exists(model_path):
    print(f"=== Test 2: Trained model on EASY ===")
    model = PPO.load(model_path)
    env = CupheadEnv(difficulty="easy")
    wins = 0
    for ep in range(10):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            done = term or trunc
        won = info.get("won", False)
        if won: wins += 1
        bhp = info["boss_hp"]
        print(f"  Ep {ep+1}: {'WON' if won else 'LOST'} | Reward: {total_reward:.1f} | Boss HP: {bhp}")
    print(f"Trained: {wins}/10 wins")
    env.close()
else:
    print(f"No model at {model_path}")
