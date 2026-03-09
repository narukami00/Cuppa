import os
from stable_baselines3 import PPO
from cuphead_env import CupheadEnv
import glob

latest_model = max(glob.glob("models/cuphead_medium*.zip"), key=os.path.getctime)

env = CupheadEnv(difficulty="medium")
model = PPO.load(latest_model)

wins = 0
episodes = 50

for ep in range(episodes):
    obs, _ = env.reset()
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc
        
    if info.get('won', False):
        wins += 1

print(f"\n--- Medium Model Evaluation ({episodes} episodes) ---")
print(f"Wins: {wins}/{episodes}")
print(f"Current True Win Rate: {(wins/episodes)*100:.1f}%\n")
    
env.close()
