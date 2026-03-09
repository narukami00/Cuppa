import pygame
import random
import math
from config import *
from projectiles import BossAttack

class Boss:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.width = BOSS_WIDTH
        self.height = BOSS_HEIGHT
        self.rect = pygame.Rect(self.x, self.y, self.width, self.height)
        self.color = BOSS_COLOR
        
        self.hp = BOSS_HP
        self.vx = 0.0
        self.vy = 0.0
        
        # State machine
        self.state = "IDLE"
        self.state_timer = 2.0
        
        self.attacks = []
        self.facing_right = False
        
        try:
            import os
            self.image = pygame.image.load(os.path.join("assets", "boss.png")).convert_alpha()
            # The base PNG faces RIGHT. We store it as-is.
            self.image = pygame.transform.scale(self.image, (self.width, self.height))
        except:
            self.image = None

    def update(self, dt, player):
        self.state_timer -= dt
        
        # Physics update for Dash / Jump
        self.x += self.vx * dt
        self.y += self.vy * dt
        
        # Gravity
        if self.y + self.height < GROUND_Y:
            self.vy += GRAVITY * dt
        else:
            self.y = GROUND_Y - self.height
            if self.vy > 0:
                self.vy = 0.0
                self.vx = 0.0  # Stop moving horizontally when landing
                
        # Determine facing direction (always face player if not dashing)
        if self.state != "DASH":
            self.facing_right = (player.x > self.x)
        else:
            self.facing_right = (self.vx > 0)
                
        # Screen bounds for Boss
        if self.x < 0:
            self.x = 0
            self.vx = 0
            if self.state == "DASH":
                self.transition_state(player)
        elif self.x + self.width > WIDTH:
            self.x = WIDTH - self.width
            self.vx = 0
            if self.state == "DASH":
                self.transition_state(player)
                
        self.rect.x = int(self.x)
        self.rect.y = int(self.y)
        
        if self.state_timer <= 0:
            self.transition_state(player)
            
        # Update attacks
        for a in self.attacks[:]:
            a.update(dt)
            if a.is_off_screen():
                self.attacks.remove(a)

    def transition_state(self, player):
        self.vx = 0.0
        
        # Available states
        states = ["IDLE", "ATTACK_AIMED", "ATTACK_SPREAD", "ATTACK_TARGETED", "DASH", "JUMP"]
        next_state = random.choice(states)
        self.state = next_state
        
        # Use attack rate multiplier if set by env (higher = more aggressive)
        rate = getattr(self, '_attack_rate_mult', 1.0)
        
        if self.state == "IDLE":
            self.state_timer = max(0.3, 1.0 / rate)  # Less idle on harder modes
        elif self.state == "ATTACK_AIMED":
            self.state_timer = max(0.5, 1.0 / rate)
            self.fire_attack(player)
        elif self.state == "ATTACK_SPREAD":
            self.state_timer = max(0.5, 1.5 / rate)
            self.fire_spread_attack(player)
        elif self.state == "ATTACK_TARGETED":
            self.state_timer = max(0.5, 1.0 / rate)
            self.fire_targeted_attack(player)
        elif self.state == "DASH":
            self.state_timer = 0.7  # Quick lunge, not sustained charge
            # Dash generally towards player
            direction = -1 if self.x > player.x else 1
            self.vx = direction * 700.0  # Fast but short
        elif self.state == "JUMP":
            self.state_timer = 2.0
            self.vy = -1000.0
            # Jump slightly towards player
            direction = -1 if self.x > player.x else 1
            self.vx = direction * 300.0

    def fire_attack(self, player):
        # Aim towards the player
        direction = -1.0 if self.x > player.x else 1.0
        spawn_y = self.y + self.height / 2
        
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=0.0))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=0.2))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=-0.2))
        
    def fire_spread_attack(self, player):
        # Fire towards player
        direction = -1.0 if self.x > player.x else 1.0
        spawn_y = self.y + self.height / 2
        
        # Add a little randomness to the spread so it's not perfectly identical
        offset = random.uniform(-0.1, 0.1)
        
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=-0.5 + offset))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=-0.25 + offset))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=0.0 + offset))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=0.25 + offset))
        self.attacks.append(BossAttack(self.x, spawn_y, dx=direction, dy=0.5 + offset))

    def fire_targeted_attack(self, player):
        spawn_x = self.x + self.width / 2
        spawn_y = self.y + self.height / 2
        
        target_x = player.x + player.width / 2
        target_y = player.y + player.height / 2
        
        dx = target_x - spawn_x
        dy = target_y - spawn_y
        dist = math.hypot(dx, dy)
        
        if dist > 0:
            dx /= dist
            dy /= dist
            
        # Fast targeted attack burst
        for i in range(3):
            atk = BossAttack(spawn_x, spawn_y, dx=dx, dy=dy)
            atk.speed = BOSS_ATTACK_SPEED * (1.5 + i * 0.2) # Each bullet in burst is slightly faster
            self.attacks.append(atk)

    def draw(self, surface, flash=False):
        if hasattr(self, 'image') and self.image:
            img = self.image
            # Base image faces RIGHT. Flip horizontally when facing LEFT.
            if not self.facing_right:
                img = pygame.transform.flip(img, True, False)
            # Flash white on damage
            if flash:
                flash_img = img.copy()
                flash_img.fill(WHITE, special_flags=pygame.BLEND_ADD)
                surface.blit(flash_img, self.rect)
            else:
                surface.blit(img, self.rect)
        else:
            color = WHITE if flash else self.color
            pygame.draw.rect(surface, color, self.rect)
            
        for a in self.attacks:
            a.draw(surface)

    def take_damage(self, amount=1):
        self.hp -= amount
