"""
CupheadEnv — Gymnasium Environment Wrapper (v3 — Curriculum Learning)
=====================================================================
Changes from v2:
  - Added difficulty parameter for curriculum learning
  - Easy/Medium/Hard presets change player HP and boss HP
  - Better reward scaling based on difficulty
  - Improved observation with bullet count and boss attack timing
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import pygame
import os
import math

from config import *
from player import Player
from boss import Boss


# ═══════════════════════════════════════════════════
# DIFFICULTY PRESETS
# Boss HP tripled so fights last 20-30s and dodging
# becomes essential. Player shoot rate slowed too.
# ═══════════════════════════════════════════════════
DIFFICULTIES = {
    "easy": {
        "player_hp": 10,
        "boss_hp": 150,
        "boss_attack_speed_mult": 0.7,
        "boss_attack_rate_mult": 0.8,     # Boss attacks 20% less frequently
        "shoot_cooldown": 0.25,           # Player fires every 0.25s (was 0.15)
        "max_episode_steps": 5400,        # 90 seconds
        "description": "10 HP, 150 HP boss, slow attacks",
    },
    "medium": {
        "player_hp": 7,
        "boss_hp": 200,
        "boss_attack_speed_mult": 0.8,
        "boss_attack_rate_mult": 0.9,
        "shoot_cooldown": 0.25,
        "max_episode_steps": 5400,        # 90 seconds
        "description": "7 HP, 200 HP boss, 80% atk speed",
    },
    "medium_hard": {
        "player_hp": 6,
        "boss_hp": 225,
        "boss_attack_speed_mult": 0.85,
        "boss_attack_rate_mult": 1.0,
        "shoot_cooldown": 0.25,
        "max_episode_steps": 5400,        # 90 seconds
        "description": "6 HP, 225 HP boss, 85% atk speed",
    },
    "pre_hard": {
        "player_hp": 3,
        "boss_hp": 250,
        "boss_attack_speed_mult": 0.92,
        "boss_attack_rate_mult": 1.1,     # Boss attacks 10% more frequently
        "shoot_cooldown": 0.25,
        "max_episode_steps": 5400,        # 90 seconds
        "description": "3 HP, 250 HP boss, 92% atk speed",
    },
    "hard": {
        "player_hp": 3,
        "boss_hp": 300,
        "boss_attack_speed_mult": 1.0,
        "boss_attack_rate_mult": 1.2,     # Boss attacks 20% more frequently
        "shoot_cooldown": 0.25,
        "max_episode_steps": 5400,        # 90 seconds
        "description": "3 HP, 300 HP boss, fast attacks",
    },
    "nightmare": {
        "player_hp": 1,
        "boss_hp": 300,
        "boss_attack_speed_mult": 1.1,
        "boss_attack_rate_mult": 1.3,     # Boss very aggressive
        "shoot_cooldown": 0.25,
        "max_episode_steps": 5400,        # 90 seconds
        "description": "1 HP! 300 HP boss, aggressive",
    },
}


class CupheadEnv(gym.Env):
    """
    Custom Gymnasium environment for the Cuphead boss fight.
    
    Supports difficulty levels for curriculum learning:
      - easy:   10 HP player, 50 HP boss, slower attacks
      - medium: 5 HP player, 75 HP boss
      - hard:   3 HP player, 100 HP boss (original difficulty)
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}
    
    MAX_TRACKED_PROJECTILES = 5
    BOSS_STATES = ["IDLE", "ATTACK_AIMED", "ATTACK_SPREAD", "ATTACK_TARGETED", "DASH", "JUMP"]
    
    def __init__(self, render_mode=None, seed=None, difficulty="easy"):
        super().__init__()
        
        self.render_mode = render_mode
        self.base_seed = seed
        self.episode_count = 0
        
        # ── Difficulty Settings ──
        if difficulty not in DIFFICULTIES:
            difficulty = "easy"
        self.difficulty = difficulty
        self.diff_config = DIFFICULTIES[difficulty]
        self.train_player_hp = self.diff_config["player_hp"]
        self.train_boss_hp = self.diff_config["boss_hp"]
        self.attack_speed_mult = self.diff_config["boss_attack_speed_mult"]
        self.attack_rate_mult = self.diff_config.get("boss_attack_rate_mult", 1.0)
        self.shoot_cooldown_rate = self.diff_config.get("shoot_cooldown", 0.25)
        self.max_episode_steps = 3000
        
        # ── Action Space: 6 binary buttons ──
        # [left, right, jump, shoot, dash, down(fast-fall)]
        self.action_space = spaces.MultiDiscrete([2, 2, 2, 2, 2, 2])
        
        # ── Observation Space ──
        # Player: x, y, vx, vy, hp_ratio, grounded, invincible, dash_ready = 8
        # Boss: x, y, vx, vy, hp_ratio, state_one_hot(6) = 11
        # Relative: dx, dy, dist = 3
        # Combat: num_active_bullets_ratio, player_facing_boss = 2
        # Projectiles: 5 * (rel_x, rel_y, dx, dy) = 20
        # Total: 8 + 11 + 3 + 2 + 20 = 44
        obs_size = 8 + 11 + 3 + 2 + (self.MAX_TRACKED_PROJECTILES * 4)
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(obs_size,), dtype=np.float32
        )
        
        # ── Pygame Setup ──
        if not pygame.get_init():
            pygame.init()
            
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption(f"Cuphead RL [{difficulty.upper()}]")
            self.clock = pygame.time.Clock()
        else:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            self.screen = pygame.Surface((WIDTH, HEIGHT))
            self.clock = None
            
        # ── State ──
        self.player = None
        self.boss = None
        self.step_count = 0
        self.prev_boss_hp = 0
        self.prev_player_hp = 0
        self.frames_since_damage = 0
    
    def reset(self, seed=None, options=None):
        """Reset for a new episode with randomized seed."""
        super().reset(seed=seed)
        
        # Different seed per episode for variety
        if self.base_seed is not None:
            episode_seed = self.base_seed + self.episode_count
        else:
            episode_seed = random.randint(0, 100000)
        random.seed(episode_seed)
        self.episode_count += 1
        
        # Create entities with difficulty-adjusted HP
        self.player = Player(100, GROUND_Y - PLAYER_HEIGHT)
        self.player.hp = self.train_player_hp
        self.player.shoot_rate = self.shoot_cooldown_rate  # Apply difficulty fire rate
        
        self.boss = Boss(WIDTH - BOSS_WIDTH - 100, GROUND_Y - BOSS_HEIGHT)
        self.boss.hp = self.train_boss_hp
        # Scale boss attack timers (lower = more aggressive)
        self.boss._attack_rate_mult = self.attack_rate_mult
        
        # Reset counters
        self.step_count = 0
        self.prev_boss_hp = self.train_boss_hp
        self.prev_player_hp = self.train_player_hp
        self.frames_since_damage = 0
        self.shoot_hold_frames = 0
        self._evasive_dash_rewarded = False
        
        self._jumped_over_dash = False
        self._air_dashed_over_dash = False
        self._dash_dodge_survive_timer = 0
        
        return self._get_obs(), {}
    
    def step(self, action):
        """Advance one frame."""
        self.step_count += 1
        self.frames_since_damage += 1
        
        # Convert actions to keys — but DON'T pass shoot key through
        # We handle shooting directly to avoid the charge mechanic bug
        keys = self._action_to_keys(action)
        
        boss_hp_before = self.boss.hp
        player_hp_before = self.player.hp
        
        # Update game — player.update handles movement, gravity, etc.
        # But we disable the Z key so the charge mechanic doesn't interfere
        self.player.update(DT, keys)
        
        # Direct shooting: bypass the broken charge mechanic
        if action[3]:  # Shoot action
            # 🎯 Auto-align: always face the boss when firing!
            # (Without this, dodging away makes you shoot the wrong way and lose all DPS)
            self.player.facing_right = (self.boss.x + self.boss.width/2 > self.player.x + self.player.width/2)
            
            self.shoot_hold_frames = getattr(self, 'shoot_hold_frames', 0) + 1
            # Fire normal shot every shoot_rate
            self.player.shoot(DT, is_charged=False)
            # Auto-fire charged shot after holding enough
            if self.shoot_hold_frames >= 60:
                self.player.shoot(DT, is_charged=True)
                self.shoot_hold_frames = 0  # Consume the charge
        else:
            # rl agent flickering shouldn't destroy the charge instantly
            self.shoot_hold_frames = max(0, getattr(self, 'shoot_hold_frames', 0) - 2)
        
        self.boss.update(DT, self.player)
        
        # Apply attack speed modifier to boss projectiles
        if self.attack_speed_mult != 1.0:
            for atk in self.boss.attacks:
                # Only apply on the frame the attack was created
                if not hasattr(atk, '_speed_adjusted'):
                    atk.speed *= self.attack_speed_mult
                    atk._speed_adjusted = True
        
        # Collision detection
        hits_on_boss = 0
        damage_to_boss = 0
        
        for b in self.player.bullets[:]:
            if b.rect.colliderect(self.boss.rect):
                self.boss.take_damage(amount=b.damage)
                damage_to_boss += b.damage
                hits_on_boss += 1
                self.player.bullets.remove(b)
                
        player_got_hit = False
        for a in self.boss.attacks[:]:
            if a.rect.colliderect(self.player.rect):
                hp_before_hit = self.player.hp
                self.player.take_damage()
                if self.player.hp < hp_before_hit:
                    player_got_hit = True
                self.boss.attacks.remove(a)
                
        if self.player.rect.colliderect(self.boss.rect):
            hp_before_hit = self.player.hp
            self.player.take_damage()
            if self.player.hp < hp_before_hit:
                player_got_hit = True
            if self.player.x < self.boss.x:
                self.player.x = self.boss.x - self.player.width - 10
            else:
                self.player.x = self.boss.rect.right + 10
            self.player.vx = 0
        
        # Compute reward
        reward = self._compute_reward(
            boss_hp_before, player_hp_before,
            hits_on_boss, damage_to_boss, player_got_hit
        )
        
        # Update tracking for next step's reward computation
        self.prev_boss_hp = self.boss.hp
        self.prev_player_hp = self.player.hp
        
        # Termination
        terminated = False
        truncated = False
        won = False
        
        if self.player.hp <= 0:
            terminated = True
            reward += -50.0  # Heavy death penalty
            
        elif self.boss.hp <= 0:
            terminated = True
            won = True
            speed_bonus = max(0, (self.max_episode_steps - self.step_count) / self.max_episode_steps) * 50
            hp_bonus = (self.player.hp / self.train_player_hp) * 50
            reward += 500.0 + speed_bonus + hp_bonus  # MASSIVE win bonus — must dominate
            
        if self.step_count >= self.max_episode_steps:
            truncated = True
            damage_ratio = 1.0 - (self.boss.hp / self.train_boss_hp)
            reward += damage_ratio * 15.0  # Partial credit for damage
        
        obs = self._get_obs()
        # IMPORTANT: 'won' must be a simple bool that survives VecEnv auto-reset
        info = {
            "won": won,
            "player_hp": self.player.hp,
            "boss_hp": self.boss.hp,
            "step": self.step_count,
            "difficulty": self.difficulty,
        }
        
        if self.render_mode == "human":
            self._render_frame()
        
        return obs, reward, terminated, truncated, info
    
    def _action_to_keys(self, action):
        class FakeKeys:
            def __init__(self, a):
                self._map = {
                    pygame.K_LEFT:  bool(a[0]),
                    pygame.K_RIGHT: bool(a[1]),
                    pygame.K_UP:    bool(a[2]),
                    pygame.K_z:     False,   # Disabled! Shooting handled directly in step()
                    pygame.K_x:     bool(a[4]),
                    pygame.K_DOWN:  bool(a[5]) if len(a) > 5 else False,
                }
            def __getitem__(self, key):
                return self._map.get(key, False)
        return FakeKeys(action)
    
    def _get_obs(self):
        p = self.player
        b = self.boss
        
        pcx = p.x + p.width / 2
        pcy = p.y + p.height / 2
        bcx = b.x + b.width / 2
        bcy = b.y + b.height / 2
        
        # Player (8)
        player_obs = np.array([
            p.x / WIDTH,
            p.y / HEIGHT,
            np.clip(p.vx / 1000.0, -1, 1),
            np.clip(p.vy / 1500.0, -1, 1),
            p.hp / self.train_player_hp,
            1.0 if p.is_grounded else 0.0,
            1.0 if p.invincible_timer > 0 else 0.0,
            1.0 if p.dash_cooldown <= 0 else 0.0,
        ], dtype=np.float32)
        
        # Boss (11)
        state_one_hot = np.zeros(len(self.BOSS_STATES), dtype=np.float32)
        if b.state in self.BOSS_STATES:
            state_one_hot[self.BOSS_STATES.index(b.state)] = 1.0
            
        boss_obs = np.concatenate([
            np.array([
                b.x / WIDTH,
                b.y / HEIGHT,
                np.clip(b.vx / 1000.0, -1, 1),
                np.clip(b.vy / 1500.0, -1, 1),
                b.hp / self.train_boss_hp,
            ], dtype=np.float32),
            state_one_hot
        ])
        
        # Relative (3)
        dx = (bcx - pcx) / WIDTH
        dy = (bcy - pcy) / HEIGHT
        dist = math.hypot(dx, dy)
        relative_obs = np.array([dx, dy, dist], dtype=np.float32)
        
        # Combat info (2)
        num_attacks = min(len(b.attacks), 10) / 10.0
        facing_boss = 1.0 if (
            (p.facing_right and b.x > p.x) or
            (not p.facing_right and b.x < p.x)
        ) else 0.0
        combat_obs = np.array([num_attacks, facing_boss], dtype=np.float32)
        
        # Nearest projectiles (20)
        proj_obs = np.zeros(self.MAX_TRACKED_PROJECTILES * 4, dtype=np.float32)
        if b.attacks:
            sorted_attacks = sorted(
                b.attacks,
                key=lambda a: (a.x - pcx)**2 + (a.y - pcy)**2
            )
            for i, atk in enumerate(sorted_attacks[:self.MAX_TRACKED_PROJECTILES]):
                base = i * 4
                proj_obs[base] = (atk.x - pcx) / WIDTH
                proj_obs[base+1] = (atk.y - pcy) / HEIGHT
                proj_obs[base+2] = np.clip(atk.dx, -1, 1)
                proj_obs[base+3] = np.clip(atk.dy, -1, 1)
        
        obs = np.concatenate([player_obs, boss_obs, relative_obs, combat_obs, proj_obs])
        return np.clip(obs, -2.0, 2.0).astype(np.float32)
    
    def _compute_reward(self, boss_hp_before, player_hp_before,
                         hits_on_boss, damage_to_boss, player_got_hit):
        reward = 0.0
        
        # ── POSITIVE: Hit the boss ──
        if hits_on_boss > 0:
            reward += 1.5 * hits_on_boss

        # ── POSITIVE: Survived 3 seconds without damage ──
        if self.frames_since_damage > 0 and self.frames_since_damage % 180 == 0:
            reward += 1.0
        
        # ── POSITIVE: Facing boss (can shoot) ──
        facing = (
            (self.player.facing_right and self.boss.x > self.player.x) or
            (not self.player.facing_right and self.boss.x < self.player.x)
        )
        if facing:
            reward += 0.02
        
        # ── POSITIONING: Distance from Boss ──
        dist = abs(self.player.x - self.boss.x)
        if 150 < dist < 500:
            reward += 0.01  # Optimal shooting range
        elif dist < 120 and self.boss.state != "DASH":
            reward -= 0.02  # WARNING: Too close, back away!
        
        # ── POSITIVE: Dodge boss dash sequence ──
        if self.boss.state == "DASH":
            boss_dist = abs(self.player.x - self.boss.x)
            
            # 1. Reward for jumping during dash
            if boss_dist < 300 and not self.player.is_grounded:
                if not getattr(self, '_jumped_over_dash', False):
                    reward += 2.0  # Good, you jumped
                    self._jumped_over_dash = True
                    self._dash_dodge_survive_timer = 60 # Start survival timer (1 sec)
                    
            # 2. Sequential reward for air dashing after jumping
            if getattr(self, '_jumped_over_dash', False) and self.player.is_dashing and not self.player.is_grounded:
                if not getattr(self, '_air_dashed_over_dash', False):
                    reward += 3.0  # Excellent, you air dashed for extra safety
                    self._air_dashed_over_dash = True
                    
        else:
            self._jumped_over_dash = False
            self._air_dashed_over_dash = False
            
        # 3. Reward for surviving 1 second after initiating the dodge sequence
        if getattr(self, '_dash_dodge_survive_timer', 0) > 0:
            self._dash_dodge_survive_timer -= 1
            if self._dash_dodge_survive_timer == 0 and not player_got_hit:
                reward += 5.0 # Perfect dodge sequence!
            
        # ── POSITIVE: Evasive Dash (ONE-TIME per player dash) ──
        # Teach the agent to use its own X button dash invincibility to escape when cornered
        if self.player.is_dashing:
            if abs(self.player.x - self.boss.x) < 150 and self.boss.state != "IDLE": # Boss is attacking/moving and dangerously close
                if not getattr(self, '_evasive_dash_rewarded', False):
                    reward += 3.0  # Great job using dash to escape!
                    self._evasive_dash_rewarded = True
        else:
            self._evasive_dash_rewarded = False
            
        
        # ── POSITIVE: Boss HP milestones (every 25% of max HP) ──
        boss_hp_pct = self.boss.hp / self.train_boss_hp
        prev_boss_hp_pct = self.prev_boss_hp / self.train_boss_hp
        for threshold in [0.75, 0.50, 0.25]:
            if prev_boss_hp_pct > threshold >= boss_hp_pct:
                reward += 5.0  # Crossed a 25% damage milestone
        
        # ── NEGATIVE: Got hit ──
        if player_got_hit:
            reward += -10.0
            self.frames_since_damage = 0
        
        # ── NEGATIVE: Small time pressure ──
        reward += -0.003
        
        return reward
    
    def _render_frame(self):
        self.screen.fill(BLACK)
        pygame.draw.rect(self.screen, (40, 40, 40), (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        
        self.player.draw(self.screen)
        self.boss.draw(self.screen)
        
        font = pygame.font.SysFont(None, 24)
        
        # Health bars
        pygame.draw.rect(self.screen, RED, (20, 50, 200, 20))
        pw = max(0, int(200 * (self.player.hp / self.train_player_hp)))
        pygame.draw.rect(self.screen, GREEN, (20, 50, pw, 20))
        
        pygame.draw.rect(self.screen, RED, (WIDTH - 420, 50, 400, 20))
        bw = max(0, int(400 * (self.boss.hp / self.train_boss_hp)))
        pygame.draw.rect(self.screen, MAGENTA, (WIDTH - 420, 50, bw, 20))
        
        info_text = font.render(
            f'[{self.difficulty.upper()}] Step: {self.step_count} | '
            f'Boss HP: {self.boss.hp}/{self.train_boss_hp} | '
            f'Player HP: {self.player.hp}/{self.train_player_hp} | '
            f'Ep: {self.episode_count}',
            True, WHITE
        )
        self.screen.blit(info_text, (WIDTH // 2 - info_text.get_width() // 2, 20))
        
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
        if self.clock:
            self.clock.tick(FPS)
    
    def render(self):
        if self.render_mode == "human":
            self._render_frame()
    
    def close(self):
        if self.render_mode == "human":
            pygame.quit()
