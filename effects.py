import pygame
import random
import math
from config import *

class Particle:
    """A small visual-only particle for hit effects, explosions, etc."""
    def __init__(self, x, y, color, velocity=None, lifetime=0.5, size=4):
        self.x = float(x)
        self.y = float(y)
        self.color = color
        self.lifetime = lifetime
        self.max_lifetime = lifetime
        self.size = size
        
        if velocity:
            self.vx, self.vy = velocity
        else:
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(100, 400)
            self.vx = math.cos(angle) * speed
            self.vy = math.sin(angle) * speed

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 600 * dt  # gravity on particles
        self.lifetime -= dt

    def draw(self, surface):
        alpha = max(0, self.lifetime / self.max_lifetime)
        current_size = max(1, int(self.size * alpha))
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), current_size)

    @property
    def is_dead(self):
        return self.lifetime <= 0


class ScreenShake:
    """Manages screen shake offset for juicy hit feedback."""
    def __init__(self):
        self.intensity = 0.0
        self.duration = 0.0
        self.offset_x = 0
        self.offset_y = 0
        
    def trigger(self, intensity=8, duration=0.15):
        self.intensity = intensity
        self.duration = duration
        
    def update(self, dt):
        if self.duration > 0:
            self.duration -= dt
            self.offset_x = random.randint(-int(self.intensity), int(self.intensity))
            self.offset_y = random.randint(-int(self.intensity), int(self.intensity))
            self.intensity *= 0.9  # decay
        else:
            self.offset_x = 0
            self.offset_y = 0
            
    @property
    def offset(self):
        return (self.offset_x, self.offset_y)


class EffectsManager:
    """Central manager for all visual effects."""
    def __init__(self):
        self.particles = []
        self.screen_shake = ScreenShake()
        
    def spawn_hit_particles(self, x, y, color=YELLOW, count=8):
        for _ in range(count):
            size = random.randint(2, 6)
            lifetime = random.uniform(0.2, 0.6)
            self.particles.append(Particle(x, y, color, lifetime=lifetime, size=size))
    
    def spawn_boss_hit(self, x, y):
        self.spawn_hit_particles(x, y, color=YELLOW, count=6)
        self.screen_shake.trigger(intensity=5, duration=0.1)
        
    def spawn_player_hit(self, x, y):
        self.spawn_hit_particles(x, y, color=RED, count=12)
        self.screen_shake.trigger(intensity=12, duration=0.2)
        
    def spawn_boss_death(self, x, y):
        for _ in range(40):
            size = random.randint(4, 10)
            lifetime = random.uniform(0.5, 1.5)
            color = random.choice([RED, YELLOW, (255, 128, 0), WHITE])
            self.particles.append(Particle(x, y, color, lifetime=lifetime, size=size))
        self.screen_shake.trigger(intensity=20, duration=0.4)
        
    def update(self, dt):
        self.screen_shake.update(dt)
        for p in self.particles[:]:
            p.update(dt)
            if p.is_dead:
                self.particles.remove(p)
                
    def draw(self, surface):
        for p in self.particles:
            p.draw(surface)
