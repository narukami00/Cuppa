import os
from stable_baselines3 import PPO
from cuphead_env import CupheadEnv

model_path = "models/cuphead_ppo_latest.zip"
env = CupheadEnv(difficulty="easy")
model = PPO.load(model_path)

for ep in range(3):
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
        "total": 0
    }
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        
        # Reverse engineer the reward components for logging
        stats["total"] += r
        if r == -50: stats["deaths"] -= 50
        elif r > 400: stats["win"] = r
        elif r == -10 or r == -10-0.003: stats["damage_taken"] -= 10
        elif r >= 5 and env.boss.state == "DASH": stats["dodges"] += 5
        elif r >= 5 and "milestone" in str(r): stats["milestones"] += 5
        elif r > 1.4 and env.boss.hp < env.train_boss_hp: stats["hits"] += 1.5
        elif r >= 1 and r < 1.5: stats["survival"] += 1
        
        done = term or trunc
        
    print(f"Ep {ep+1}: {'WON' if info.get('won', False) else 'LOST'} at step {info['step']} | Boss HP: {info['boss_hp']}")
    print(f"  Total Reward: {stats['total']:.1f}")
    print(f"  Breakdown: hits:{stats['hits']:.1f}, dodges:{stats['dodges']:.1f}, surv:{stats['survival']:.1f}, mile:{stats['milestones']}, dmg:{stats['damage_taken']}, death:{stats['deaths']}, win:{stats['win']}")
    
env.close()
