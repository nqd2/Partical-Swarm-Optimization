import numpy as np
from types_def.config import PSOConfig

class Particle:
    def __init__(self, config: PSOConfig, dim: int = 2):
        self.config = config
        self.dim = dim
        low, high = config.bounds
        self.position = np.random.uniform(low, high, dim)
        self.velocity = np.random.uniform(-1, 1, dim)
        
        self.best_position = self.position.copy()
        self.best_value = float('inf')
        self.current_value = float('inf')
        
        # --- NEW: Store position history to draw trail ---
        self.history = [self.position.copy()] 

    def evaluate(self, func):
        self.current_value = func(self.position)
        if self.current_value < self.best_value:
            self.best_value = self.current_value
            self.best_position = self.position.copy()

    def update_velocity(self, global_best_pos: np.ndarray):
        r1 = np.random.rand(self.dim)
        r2 = np.random.rand(self.dim)
        
        inertia = self.config.w * self.velocity
        cognitive = self.config.c1 * r1 * (self.best_position - self.position)
        social = self.config.c2 * r2 * (global_best_pos - self.position)
        
        new_vel = inertia + cognitive + social
        
        magnitude = np.linalg.norm(new_vel)
        if magnitude > self.config.max_velocity:
            new_vel = (new_vel / magnitude) * self.config.max_velocity
            
        self.velocity = new_vel

    def move(self):
        self.position += self.velocity
        low, high = self.config.bounds
        self.position = np.clip(self.position, low, high)
        
        # --- NEW: Update history ---
        self.history.append(self.position.copy())
        # If trail is too long, trim the beginning
        if len(self.history) > self.config.trail_length:
            self.history.pop(0)