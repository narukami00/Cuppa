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

for ep in range(10):
    obs, _ = env.reset()
    done = False
    
    stats = {
        "hits": 0,
        "milestones": 0,
        "dodges": 0,
        "survival": 0,
        "deaths": 0,
        "damage_taken": 0,
        "win": 0,
        "total": 0,
        "steps": 0
    }
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        
        stats["steps"] += 1
        stats["total"] += r
        if r <= -40: stats["deaths"] += 1
        elif r > 400: stats["win"] = r
        elif r < -5: stats["damage_taken"] += 1  # -10 penalty
        elif r >= 5 and env.boss.state == "DASH": stats["dodges"] += 1
        elif r >= 5 and "milestone" in str(r): stats["milestones"] += 1
        elif r > 1.4 and r < 5 and env.boss.hp < env.train_boss_hp: stats["hits"] += 1
        elif r >= 1 and r < 1.5: stats["survival"] += 1
        
        done = term or trunc
        
    print(f"Ep {ep+1}: {'WON' if info.get('won', False) else 'LOST'} at step {info['step']} | Boss HP: {info['boss_hp']}")
    print(f"  Total Reward: {stats['total']:.1f}")
    print(f"  Breakdown: hits:{stats['hits']}, dodges:{stats['dodges']}, surv:{stats['survival']}, dmg_taken:{stats['damage_taken']} times, death:{stats['deaths']}, win:{stats['win']:.1f}")
    
env.close()
