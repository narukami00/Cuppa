import os
from stable_baselines3 import PPO
from cuphead_env import CupheadEnv
import glob

# Find the most recent medium_hard model
models = glob.glob("models/cuphead_medium_hard*.zip")
if not models:
    print("No medium_hard models found!")
    exit()

latest_model = max(models, key=os.path.getctime)
print(f"Testing model: {latest_model}")

env = CupheadEnv(difficulty="medium_hard")
model = PPO.load(latest_model)

wins = 0
episodes = 50

total_stats = {
    "hits": 0, "dodges": 0, "damage_taken": 0, "deaths": 0, "total_reward": 0
}

for ep in range(episodes):
    obs, _ = env.reset()
    done = False
    ep_reward = 0
    ep_stats = {"hits": 0, "dodges": 0, "damage_taken": 0, "deaths": 0}
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        
        ep_reward += r
        if r <= -40: ep_stats["deaths"] += 1
        elif r < -5: ep_stats["damage_taken"] += 1 
        elif r >= 5 and env.boss.state == "DASH": ep_stats["dodges"] += 1
        elif r > 1.4 and r < 5 and env.boss.hp < env.train_boss_hp: ep_stats["hits"] += 1
        
        done = term or trunc
        
    for k in ep_stats: total_stats[k] += ep_stats[k]
    total_stats["total_reward"] += ep_reward
    
    if info.get('won', False):
        wins += 1

print(f"\n--- Medium-Hard Model Evaluation ({episodes} episodes) ---")
print(f"Wins: {wins}/{episodes}")
print(f"Current True Win Rate: {(wins/episodes)*100:.1f}%")
print(f"Average Reward: {total_stats['total_reward']/episodes:.1f}")
print(f"Average Hits/Ep: {total_stats['hits']/episodes:.1f}")
print(f"Average Dodges/Ep: {total_stats['dodges']/episodes:.1f}")
print(f"Average Damage Taken/Ep: {total_stats['damage_taken']/episodes:.1f}")
print(f"Average Deaths/Ep: {total_stats['deaths']/episodes:.1f}")
    
env.close()
