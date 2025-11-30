import numpy as np
from typing import List, Any
from types_def.config import PSOConfig
from pso.particle import Particle

class PSOOptimizer:
    def __init__(self, config: PSOConfig, objective_func: Any):
        self.config = config
        self.objective_func = objective_func
        self.swarm: List[Particle] = [Particle(config) for _ in range(config.n_particles)]
        
        self.global_best_pos = np.array([float('inf'), float('inf')])
        self.global_best_val = float('inf')
        
        # Init Evaluation
        self._evaluate_swarm()

    def _evaluate_swarm(self):
        """Helper function to evaluate entire swarm and update GBest"""
        for particle in self.swarm:
            particle.evaluate(self.objective_func)
            if particle.best_value < self.global_best_val:
                self.global_best_val = particle.best_value
                self.global_best_pos = particle.best_position.copy()

    def set_mouse_target(self, x, y):
        """
        When moving target (Mouse click):
        1. Update objective function.
        2. Reset memory of all particles (MOST IMPORTANT).
        """
        # 1. Shift function center
        self.objective_func.set_center(x, y)
        
        # 2. Reset Global Best temporarily to infinity (to search from scratch)
        self.global_best_val = float('inf')
        
        # 3. --- FIX WRONG CONVERGENCE BUG ---
        # Force particles to forget old achievements (pBest) because landscape has changed
        for p in self.swarm:
            # Reset best value to infinity
            p.best_value = float('inf')
            # Reset best position to current position (to start exploring again)
            p.best_position = p.position.copy()
            
            # Re-evaluate immediately at current position with NEW objective function
            # Without this step, particles will be out of sync for 1 step
            p.evaluate(self.objective_func)
            
            # Update GBest immediately
            if p.best_value < self.global_best_val:
                self.global_best_val = p.best_value
                self.global_best_pos = p.best_position.copy()

    def explore_background(self) -> bool:
        changed = False
        low, high = self.config.bounds
        random_samples = np.random.uniform(low, high, (self.config.n_particles, 2))
        for pos in random_samples:
            val = self.objective_func(pos)
            if val < self.global_best_val:
                self.global_best_val = val
                self.global_best_pos = pos.copy()
                changed = True
        return changed

    def run_one_iteration(self):
        # 1. Update Fitness & GBest
        for particle in self.swarm:
            particle.evaluate(self.objective_func)
            if particle.best_value < self.global_best_val:
                self.global_best_val = particle.best_value
                self.global_best_pos = particle.best_position.copy()
        
        # 2. Move
        positions = []
        for particle in self.swarm:
            particle.update_velocity(self.global_best_pos)
            particle.move()
            positions.append(particle.position)
            
        return np.array(positions)

    def get_global_best(self):
        return self.global_best_pos, self.global_best_val