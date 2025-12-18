import numpy as np
from pso.optimizer import PSOOptimizer
from pso.particle import Particle
from types_def.config import PSOConfig

# CF-PSO (Constriction Factor PSO)
class CFPSOOptimizer(PSOOptimizer):
    """
    Constriction Factor PSO (CF-PSO) implementation.
    
    Theory:
        Introduced by Clerc and Kennedy (2002).
        Uses a constriction factor 'Chi' (χ) to control the magnitude of the velocity.
        It ensures convergence without explicitly clamping V_max (though V_max is often still used).
        
        The standard coefficients are typically:
        phi = c1 + c2 > 4 (usually 4.1)
        chi = 2 / |2 - phi - sqrt(phi^2 - 4*phi)|
    """
    def __init__(self, config: PSOConfig, objective_func):
        """
        Initialize CF-PSO optimizer.
        
        It automatically recalculates inertia weight (w) and acceleration coefficients (c1, c2)
        based on the Constriction Factor theory.
        """
        # Standard configuration for CF-PSO stability:
        config.c1 = 2.05
        config.c2 = 2.05
        phi = config.c1 + config.c2
        
        # Calculate the Constriction Factor (Chi)
        chi = 2 / np.abs(2 - phi - np.sqrt(phi**2 - 4*phi))
        
        # Apply Constriction Factor to weights:
        config.w = chi
        config.c1 = chi * config.c1
        config.c2 = chi * config.c2
        
        # Call parent initializer to setup the swarm with these new parameters
        super().__init__(config, objective_func)

        print("\n--- CF-PSO VERIFICATION ---")
        print(f"Theoretical w (approx 0.729): {self.config.w}")
        print(f"Theoretical c1/c2 (approx 1.496): {self.config.c1}")
        print("---------------------------")

# Binary PSO (BPSO)
class BinaryParticle(Particle):
    """
    Particle for Discrete/Binary spaces (0 or 1).
    """
    def __init__(self, config: PSOConfig, dim: int = 2):
        super().__init__(config, dim)
        # Override initialization: Position must be binary (0 or 1)
        self.position = np.random.randint(0, 2, dim)
        self.best_position = self.position.copy()
        
    def move(self):
        """
        Update position based on Sigmoid transfer function.
        
        Logic:
            1. Velocity is treated as a probability threshold, not a physical step size.
            2. Sigmoid(v) converts velocity to a probability range [0, 1].
            3. If random() < Sigmoid(v), bit becomes 1, else 0.
        """
        # Sigmoid function: S(v) = 1 / (1 + e^-v)
        # Transforms velocity into probability S(v) in [0, 1]
        sigmoid_v = 1 / (1 + np.exp(-self.velocity))
        
        # Generate random threshold for each dimension
        rand_vals = np.random.rand(self.dim)

        # Update position:
        self.position = np.where(rand_vals < sigmoid_v, 1, 0)

        if np.random.rand() < 0.01: 
            print(f"[BPSO Check] Position vector: {self.position}")
        
        # Update history for visualization (optional for binary but kept for compatibility)
        self.history.append(self.position.copy())
        if len(self.history) > self.config.trail_length:
            self.history.pop(0)

class BinaryPSOOptimizer(PSOOptimizer):
    """
    Binary PSO Optimizer class.
    Adapted for problems where the search space is discrete (e.g., Feature Selection, Knapsack).
    """
    def __init__(self, config: PSOConfig, objective_func):
        # We must override __init__ to spawn 'BinaryParticle' instead of standard 'Particle'.
        self.config = config
        self.objective_func = objective_func
        
        # Initialize swarm with BinaryParticles
        self.swarm = [BinaryParticle(config) for _ in range(config.n_particles)]
        
        self.global_best_pos = np.array([float('inf'), float('inf')])
        self.global_best_val = float('inf')
        
        # Initial evaluation
        self._evaluate_swarm()

# Hybrid PSO (Combined with Local Search)
class HybridPSOOptimizer(PSOOptimizer):
    """
    Hybrid PSO: Combines Global Search (PSO) with Local Search (e.g., Hill Climbing).
    
    Strategy:
        1. Run standard PSO iteration to explore the search space.
        2. Apply Local Search on the Global Best (GBest) position to refine the solution.
        This prevents the swarm from getting stuck in local optima close to the global optimum.
    """
    def run_one_iteration(self):
        # 1. Execute standard PSO step (Velocity update -> Move -> Evaluate)
        positions = super().run_one_iteration()
        
        # 2. Apply Local Search to improve the Global Best
        self._apply_local_search()
        
        return positions
        
    def _apply_local_search(self, step_size=0.1, max_steps=10):
        """
        Simple Stochastic Hill Climbing around the current Global Best.
        
        Args:
            step_size (float): The radius of the neighborhood to search.
            max_steps (int): Number of attempts to find a better neighbor.
        """
        current_pos = self.global_best_pos.copy()
        current_val = self.global_best_val
        
        for _ in range(max_steps):
            # Generate a candidate neighbor by adding random noise
            noise = np.random.uniform(-step_size, step_size, size=current_pos.shape)
            neighbor = current_pos + noise
            
            # Ensure the neighbor stays within the defined problem bounds
            low, high = self.config.bounds
            neighbor = np.clip(neighbor, low, high)
            
            # Evaluate the neighbor
            val = self.objective_func(neighbor)
            
            # Greedy selection: If neighbor is better, move there
            if val < current_val:
                # print(f"[Hybrid Check] Local Search improved GBest! {current_val:.5f} -> {val:.5f}")
                current_pos = neighbor
                current_val = val
                
        # Update the main Global Best if Local Search found a superior solution
        if current_val < self.global_best_val:
            self.global_best_val = current_val
            self.global_best_pos = current_pos