import pygame

# Screen Dimensions
WIDTH = 1280
HEIGHT = 720
FPS = 60

# Determinism
SEED = 42
DT = 1.0 / FPS  # Fixed timestep for deterministic physics

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)
MAGENTA = (255, 0, 255)

# Game Entities Configuration
GROUND_Y = HEIGHT - 100

# Player
PLAYER_WIDTH = 50
PLAYER_HEIGHT = 80
PLAYER_SPEED = 400.0       # pixels per second
PLAYER_JUMP_FORCE = -1200.0 # pixels per second
GRAVITY = 2000.0           # pixels per second^2
PLAYER_COLOR = BLUE
PLAYER_HP = 3

# Boss
BOSS_WIDTH = 150
BOSS_HEIGHT = 200
BOSS_COLOR = RED
BOSS_HP = 100

# Projectiles
BULLET_SPEED = 1000.0
BULLET_RADIUS = 10
BULLET_COLOR = YELLOW

BOSS_ATTACK_SPEED = 400.0
BOSS_ATTACK_RADIUS = 15
BOSS_ATTACK_COLOR = MAGENTA
