import pygame
from config import *
from projectiles import PlayerBullet

class Player:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.width = PLAYER_WIDTH
        self.height = PLAYER_HEIGHT
        self.rect = pygame.Rect(self.x, self.y, self.width, self.height)
        self.color = PLAYER_COLOR
        
        self.hp = PLAYER_HP
        self.vx = 0.0
        self.vy = 0.0
        self.is_grounded = True
        self.facing_right = True
        self.shoot_cooldown = 0.0
        self.shoot_rate = 0.15  # seconds between shots
        
        # New features
        self.invincible_timer = 0.0
        self.is_dashing = False
        self.dash_timer = 0.0
        self.dash_cooldown = 0.0
        self.charge_timer = 0.0
        
        self.bullets = []
        
        try:
            import os
            self.image = pygame.image.load(os.path.join("assets", "player.png")).convert_alpha()
            self.image = pygame.transform.scale(self.image, (self.width, self.height))
        except:
            self.image = None

    def update(self, dt, keys):
        # Timers update
        self.shoot_cooldown -= dt
        self.invincible_timer -= dt
        self.dash_timer -= dt
        self.dash_cooldown -= dt
        
        if self.dash_timer <= 0:
            self.is_dashing = False

        # 1. Input handling
        self.vx = 0.0
        
        # Dash input
        if keys[pygame.K_x] and self.dash_cooldown <= 0 and not self.is_dashing:
            self.is_dashing = True
            self.dash_timer = 0.3
            self.dash_cooldown = 1.0
            
        if self.is_dashing:
            # High speed, no gravity, ignore other inputs
            self.vx = (1000.0 if self.facing_right else -1000.0)
            self.vy = 0.0
        else:
            if keys[pygame.K_LEFT]:
                self.vx = -PLAYER_SPEED
                self.facing_right = False
            if keys[pygame.K_RIGHT]:
                self.vx = PLAYER_SPEED
                self.facing_right = True
                
            if keys[pygame.K_UP] and self.is_grounded:
                self.vy = PLAYER_JUMP_FORCE
                self.is_grounded = False
            
            # Fast-fall: pressing DOWN while airborne drops player quickly
            if keys[pygame.K_DOWN] and not self.is_grounded:
                self.vy = max(self.vy, 800.0)  # Fast drop

            # Charge attack logic
            if keys[pygame.K_z]:
                self.charge_timer += dt
                # Normal shooting while holding but not fully charged
                if self.charge_timer < 1.0:
                    self.shoot(dt, is_charged=False)
            else:
                # Released Z
                if self.charge_timer >= 1.0:
                    self.shoot(dt, is_charged=True)
                self.charge_timer = 0.0

            # 2. Physics & Gravity
            if not self.is_grounded:
                self.vy += GRAVITY * dt

        self.x += self.vx * dt
        self.y += self.vy * dt

        # 3. Collision with Ground
        if self.y + self.height >= GROUND_Y:
            self.y = GROUND_Y - self.height
            if self.vy > 0:
                self.vy = 0.0
                self.is_grounded = True
            
        # 4. Screen Boundaries
        if self.x < 0:
            self.x = 0
        elif self.x + self.width > WIDTH:
            self.x = WIDTH - self.width

        # Update Rect
        self.rect.x = int(self.x)
        self.rect.y = int(self.y)
        
        # 5. Update Bullets
        for b in self.bullets[:]:
            b.update(dt)
            if b.is_off_screen():
                self.bullets.remove(b)

    def shoot(self, dt, is_charged=False):
        if is_charged:
            direction = 1 if self.facing_right else -1
            spawn_x = self.x + self.width if self.facing_right else self.x
            spawn_y = self.y + self.height / 2
            
            # Big blue charged shot
            bullet = PlayerBullet(spawn_x, spawn_y, direction)
            bullet.radius = 30 # Increased radius
            bullet.color = CYAN
            bullet.damage = 10 # 10x damage!
            bullet.is_charged = True
            
            self.bullets.append(bullet)
            self.shoot_cooldown = self.shoot_rate
            
        elif self.shoot_cooldown <= 0:
            direction = 1 if self.facing_right else -1
            spawn_x = self.x + self.width if self.facing_right else self.x
            spawn_y = self.y + self.height / 2
            
            bullet = PlayerBullet(spawn_x, spawn_y, direction)
            bullet.damage = 1
            bullet.is_charged = False
            self.bullets.append(bullet)
            self.shoot_cooldown = self.shoot_rate

    def draw(self, surface):
        # Flash if invincible
        if self.invincible_timer > 0:
            # Flash 5 times a second
            if int(self.invincible_timer * 10) % 2 == 0:
                self._draw_self(surface, override_color=(100, 100, 255))
            else:
                pass # Don't draw to cause flickering
        elif self.is_dashing:
            self._draw_self(surface, override_color=WHITE)
        else:
            self._draw_self(surface)
            
        # Draw charge indicator (small aura or line)
        if self.charge_timer > 0 and not self.is_dashing:
            charge_ratio = min(1.0, self.charge_timer / 1.0)
            pygame.draw.rect(surface, CYAN, (self.rect.x, self.rect.y - 10, self.rect.width * charge_ratio, 5))
            
        for b in self.bullets:
            b.draw(surface)
            
    def _draw_self(self, surface, override_color=None):
        if self.image:
            img = self.image
            if not self.facing_right:
                img = pygame.transform.flip(img, True, False)
                
            if override_color:
                # Basic tint
                tinted = img.copy()
                tinted.fill(override_color, special_flags=pygame.BLEND_MULT)
                surface.blit(tinted, self.rect)
            else:
                surface.blit(img, self.rect)
        else:
            color = override_color if override_color else self.color
            pygame.draw.rect(surface, color, self.rect)
            
    def take_damage(self):
        if self.invincible_timer <= 0 and not self.is_dashing:
            self.hp -= 1
            self.invincible_timer = 3.0  # 3 seconds IFrames
