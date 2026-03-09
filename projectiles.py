import pygame
import os
import math
from config import *

# Lazy-loaded image cache (loaded AFTER pygame.init + display is set up)
_images_loaded = False
_player_bullet_img = None
_boss_bullet_img = None

def _load_bullet_images():
    """Load bullet images. Must be called AFTER pygame.init() and display.set_mode()."""
    global _images_loaded, _player_bullet_img, _boss_bullet_img
    if _images_loaded:
        return
    _images_loaded = True
    try:
        _player_bullet_img = pygame.image.load(os.path.join("assets", "player_bullet.png")).convert_alpha()
        _player_bullet_img = pygame.transform.scale(_player_bullet_img, (int(BULLET_RADIUS * 4), int(BULLET_RADIUS * 4)))
    except Exception as e:
        print(f"Warning: Could not load player_bullet.png: {e}")
        _player_bullet_img = None
    try:
        _boss_bullet_img = pygame.image.load(os.path.join("assets", "boss_bullet.png")).convert_alpha()
        _boss_bullet_img = pygame.transform.scale(_boss_bullet_img, (int(BOSS_ATTACK_RADIUS * 4), int(BOSS_ATTACK_RADIUS * 4)))
    except Exception as e:
        print(f"Warning: Could not load boss_bullet.png: {e}")
        _boss_bullet_img = None

class Bullet:
    def __init__(self, x, y, dx, dy, speed, radius, color):
        self.x = float(x)
        self.y = float(y)
        self.dx = float(dx)
        self.dy = float(dy)
        self.speed = speed
        self.radius = radius
        self.color = color
        self.rect = pygame.Rect(self.x - radius, self.y - radius, radius * 2, radius * 2)
        self.image = None
        self.rotation = 0.0

    def update(self, dt):
        """Fixed timestep update for deterministic movement."""
        self.x += self.dx * self.speed * dt
        self.y += self.dy * self.speed * dt
        self.rect.x = int(self.x - self.radius)
        self.rect.y = int(self.y - self.radius)
        # Rotate bullet for a spinning effect
        self.rotation += 360 * dt

    def draw(self, surface):
        if self.image:
            img = self.image
            
            # Scale charged shots bigger
            if getattr(self, 'is_charged', False):
                size = int(self.radius * 4)
                img = pygame.transform.scale(img, (size, size))
                tinted = img.copy()
                tinted.fill(CYAN, special_flags=pygame.BLEND_MULT)
                img = tinted
                
            # Rotate the bullet for a spinning fireball effect
            img = pygame.transform.rotate(img, self.rotation)
            
            # Center the rotated image on the bullet position
            img_rect = img.get_rect(center=(int(self.x), int(self.y)))
            surface.blit(img, img_rect)
        else:
            pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), self.radius)
            
    def is_off_screen(self):
        return (self.rect.right < 0 or self.rect.left > WIDTH or
                self.rect.bottom < 0 or self.rect.top > HEIGHT)

class PlayerBullet(Bullet):
    def __init__(self, x, y, direction):
        # Direction: 1 for right, -1 for left
        super().__init__(x, y, dx=direction, dy=0, speed=BULLET_SPEED, 
                         radius=BULLET_RADIUS, color=BULLET_COLOR)
        self.damage = 1
        self.is_charged = False
        _load_bullet_images()
        self.image = _player_bullet_img

class BossAttack(Bullet):
    def __init__(self, x, y, dx, dy):
        super().__init__(x, y, dx=dx, dy=dy, speed=BOSS_ATTACK_SPEED,
                         radius=BOSS_ATTACK_RADIUS, color=BOSS_ATTACK_COLOR)
        _load_bullet_images()
        self.image = _boss_bullet_img
