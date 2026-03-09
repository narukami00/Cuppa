import pygame
import random
import sys
import os
from config import *
from player import Player
from boss import Boss
from recorder import Recorder
from effects import EffectsManager

# Initialize Pygame
pygame.init()
pygame.font.init()

# Setup Display
screen = pygame.display.set_mode((WIDTH, HEIGHT))
render_surface = pygame.Surface((WIDTH, HEIGHT))  # Offscreen buffer for shake
pygame.display.set_caption("Cuphead Clone ML Environment")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 24)
font_large = pygame.font.SysFont(None, 48)
recorder = Recorder(fps=FPS, resolution=(128, 128))
effects = EffectsManager()

try:
    bg_image = pygame.image.load(os.path.join("assets", "background.png")).convert()
    bg_image = pygame.transform.scale(bg_image, (WIDTH, HEIGHT))
except:
    bg_image = None

def reset_game():
    """Reset game state for a new episode."""
    # Save previous episode data if recording
    if recorder.is_recording:
        recorder.stop_recording()
        
    # Determinism: Seed RNG
    random.seed(SEED)
    
    player = Player(100, GROUND_Y - PLAYER_HEIGHT)
    boss = Boss(WIDTH - BOSS_WIDTH - 100, GROUND_Y - BOSS_HEIGHT)
    
    recorder.start_recording()
    
    return player, boss

def main():
    player, boss = reset_game()
    running = True
    boss_flash_timer = 0.0

    while running:
        # 1. Event Handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        # 2. Key Input polling (Continuous)
        keys = pygame.key.get_pressed()
        
        # 3. Logic Update (Fixed timestep for determinism)
        player.update(DT, keys)
        boss.update(DT, player)
        effects.update(DT)
        boss_flash_timer -= DT
        
        # 4. Collision Detection
        # Player bullets vs Boss
        for b in player.bullets[:]:
            if b.rect.colliderect(boss.rect):
                boss.take_damage(amount=b.damage)
                effects.spawn_boss_hit(b.x, b.y)
                boss_flash_timer = 0.08  # brief white flash
                player.bullets.remove(b)
                
        # Boss attacks vs Player
        for a in boss.attacks[:]:
            if a.rect.colliderect(player.rect):
                player.take_damage()
                if player.invincible_timer > 2.9:  # just got hit
                    effects.spawn_player_hit(player.x + player.width / 2, player.y + player.height / 2)
                boss.attacks.remove(a)
                
        # Player vs Boss Direct Collision
        if player.rect.colliderect(boss.rect):
            player.take_damage()
            if player.invincible_timer > 2.9:
                effects.spawn_player_hit(player.x + player.width / 2, player.y + player.height / 2)
            # Push player away from boss
            if player.x < boss.x:
                player.x = boss.x - player.width - 10
            else:
                player.x = boss.rect.right + 10
            player.vx = 0
                
        # Win / Loss condition
        if player.hp <= 0:
            print("Game Over! Player Lost.")
            player, boss = reset_game()
            boss_flash_timer = 0.0
            
        elif boss.hp <= 0:
            print("You Win! Boss Defeated.")
            effects.spawn_boss_death(boss.x + boss.width / 2, boss.y + boss.height / 2)
            player, boss = reset_game()
            boss_flash_timer = 0.0
        
        # 5. Rendering (to offscreen buffer for shake)
        if bg_image:
            render_surface.blit(bg_image, (0, 0))
        else:
            render_surface.fill(BLACK)
            pygame.draw.rect(render_surface, WHITE, (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        
        # Draw Entities
        player.draw(render_surface)
        boss.draw(render_surface, flash=(boss_flash_timer > 0))
        
        # Draw Particles
        effects.draw(render_surface)
        
        # Draw UI (Health Bars) with backgrounds
        # Player Health
        pygame.draw.rect(render_surface, (50, 50, 50), (18, 48, 204, 24))
        pygame.draw.rect(render_surface, RED, (20, 50, 200, 20))
        pygame.draw.rect(render_surface, GREEN, (20, 50, max(0, int(200 * (player.hp / PLAYER_HP))), 20))
        player_label = font.render('PLAYER', True, WHITE)
        render_surface.blit(player_label, (22, 32))
        
        # Boss Health
        pygame.draw.rect(render_surface, (50, 50, 50), (WIDTH - 422, 48, 404, 24))
        pygame.draw.rect(render_surface, RED, (WIDTH - 420, 50, 400, 20))
        pygame.draw.rect(render_surface, MAGENTA, (WIDTH - 420, 50, max(0, int(400 * (boss.hp / BOSS_HP))), 20))
        boss_label = font.render('BOSS', True, WHITE)
        render_surface.blit(boss_label, (WIDTH - 420, 32))
        
        # Instructions
        text_surface = font.render('ARROWS: Move | UP: Jump | DOWN: Fast-fall | Z: Shoot (Hold=Charge) | X: Dash', True, WHITE)
        render_surface.blit(text_surface, (WIDTH // 2 - text_surface.get_width() // 2, HEIGHT - 30))

        # Blit render surface to screen with shake offset
        sx, sy = effects.screen_shake.offset
        screen.fill(BLACK)
        screen.blit(render_surface, (sx, sy))

        pygame.display.flip()
        
        # Capture for ML after rendering
        recorder.capture_frame(screen, keys)

        # 6. Fixed Framerate Control
        clock.tick(FPS)

    # Save immediately if quitting early
    if recorder.is_recording:
        recorder.stop_recording()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
