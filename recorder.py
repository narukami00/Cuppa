import pygame
import numpy as np
import time

class Recorder:
    def __init__(self, fps=60, resolution=(84, 84)):
        self.fps = fps
        self.resolution = resolution
        self.frames = []
        self.actions = []
        self.is_recording = False
        self.episode = 0

    def start_recording(self):
        self.is_recording = True
        self.frames = []
        self.actions = []
        print(f"Started recording episode {self.episode}")

    def stop_recording(self):
        self.is_recording = False
        self.save()
        self.episode += 1

    def capture_frame(self, screen, keys):
        if not self.is_recording:
            return
            
        # 1. Capture Action (binary array: Left, Right, Up, Z)
        action = np.array([
            1 if keys[pygame.K_LEFT] else 0,
            1 if keys[pygame.K_RIGHT] else 0,
            1 if keys[pygame.K_UP] else 0,
            1 if keys[pygame.K_z] else 0
        ], dtype=np.int8)
        
        # 2. Capture Frame (Downscale for CNN)
        small_screen = pygame.transform.scale(screen, self.resolution)
        # surfarray returns (width, height, channels)
        frame = pygame.surfarray.array3d(small_screen)
        
        # Convert to Grayscale to save space and match typical RL
        frame_gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        
        self.frames.append(frame_gray)
        self.actions.append(action)

    def save(self):
        if len(self.frames) == 0:
            return
            
        timestamp = int(time.time())
        filename = f"f:/__Projects/ML/Reinforcement Learning/Cuphead clone/data/recordings/ep_{self.episode}_{timestamp}.npz"
        
        # Stack into numpy arrays
        frames_np = np.stack(self.frames).astype(np.uint8)
        actions_np = np.stack(self.actions).astype(np.int8)
        
        np.savez_compressed(filename, frames=frames_np, actions=actions_np)
        print(f"Saved recording {filename} with {len(self.frames)} frames.")
        
        self.frames = []
        self.actions = []
