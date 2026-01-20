"""
Run Cell-free ISAC Beamforming Simulation with PSO.

This script runs the PSO optimization for the Cell-free ISAC problem
and generates results for the report.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from dataclasses import dataclass
from typing import List, Tuple

from pso.isac_env import ISACEnvironment, ISACParams
from pso.isac_objective import ISACObjective


@dataclass
class PSOConfig:
    """Configuration for PSO optimizer."""
    n_particles: int = 30
    n_iterations: int = 100
    w: float = 0.7          # Inertia weight
    c1: float = 1.5         # Cognitive coefficient
    c2: float = 1.5         # Social coefficient
    w_min: float = 0.4      # Minimum inertia (for adaptive variants)
    w_max: float = 0.9      # Maximum inertia (for adaptive variants)


class ISACPSOOptimizer:
    """
    PSO Optimizer for ISAC beamforming.
    
    Implements the standard PSO algorithm with support for variants:
    - Standard PSO (fixed inertia)
    - Linear Decreasing Weight PSO (LDW-PSO)
    - Constriction Factor PSO (CF-PSO)
    """
    
    def __init__(self, config: PSOConfig, objective: ISACObjective, variant: str = 'standard'):
        self.config = config
        self.objective = objective
        self.variant = variant
        
        self.dim = objective.dim
        self.lower_bound, self.upper_bound = objective.default_bounds
        
        # Initialize particles
        self._initialize_swarm()
        
        # History for plotting
        self.history: List[float] = []
    
    def _initialize_swarm(self):
        """Initialize particle positions and velocities."""
        n = self.config.n_particles
        
        # Random positions within bounds
        self.positions = np.random.uniform(
            self.lower_bound, self.upper_bound, (n, self.dim)
        )
        
        # Random velocities (small initial velocities)
        vel_range = (self.upper_bound - self.lower_bound) * 0.1
        self.velocities = np.random.uniform(-vel_range, vel_range, (n, self.dim))
        
        # Personal bests
        self.p_best_positions = self.positions.copy()
        self.p_best_values = np.array([self.objective(p) for p in self.positions])
        
        # Global best
        best_idx = np.argmin(self.p_best_values)
        self.g_best_position = self.p_best_positions[best_idx].copy()
        self.g_best_value = self.p_best_values[best_idx]
    
    def _get_inertia(self, iteration: int) -> float:
        """Get inertia weight based on variant."""
        if self.variant == 'standard':
            return self.config.w
        elif self.variant == 'ldw':  # Linear Decreasing Weight
            w_max = self.config.w_max
            w_min = self.config.w_min
            return w_max - (w_max - w_min) * iteration / self.config.n_iterations
        elif self.variant == 'constriction':
            # Constriction factor (Clerc & Kennedy, 2002)
            phi = self.config.c1 + self.config.c2
            if phi > 4:
                chi = 2 / abs(2 - phi - np.sqrt(phi**2 - 4*phi))
            else:
                chi = 1.0
            return chi
        else:
            return self.config.w
    
    def _update_velocity(self, i: int, w: float):
        """Update velocity of particle i."""
        r1 = np.random.rand(self.dim)
        r2 = np.random.rand(self.dim)
        
        cognitive = self.config.c1 * r1 * (self.p_best_positions[i] - self.positions[i])
        social = self.config.c2 * r2 * (self.g_best_position - self.positions[i])
        
        if self.variant == 'constriction':
            # Constriction: multiply entire velocity update by chi
            chi = w
            self.velocities[i] = chi * (self.velocities[i] + cognitive + social)
        else:
            self.velocities[i] = w * self.velocities[i] + cognitive + social
        
        # Velocity clamping
        v_max = (self.upper_bound - self.lower_bound) * 0.5
        self.velocities[i] = np.clip(self.velocities[i], -v_max, v_max)
    
    def _update_position(self, i: int):
        """Update position of particle i."""
        self.positions[i] = self.positions[i] + self.velocities[i]
        
        # Boundary handling (reflection)
        for d in range(self.dim):
            if self.positions[i, d] < self.lower_bound[d]:
                self.positions[i, d] = self.lower_bound[d]
                self.velocities[i, d] *= -0.5
            elif self.positions[i, d] > self.upper_bound[d]:
                self.positions[i, d] = self.upper_bound[d]
                self.velocities[i, d] *= -0.5
    
    def run(self) -> Tuple[np.ndarray, float]:
        """
        Run the PSO optimization.
        
        Returns:
            best_position: The optimal solution found.
            best_value: The objective value at the optimal solution.
        """
        for t in range(self.config.n_iterations):
            w = self._get_inertia(t)
            
            for i in range(self.config.n_particles):
                # Update velocity and position
                self._update_velocity(i, w)
                self._update_position(i)
                
                # Evaluate
                value = self.objective(self.positions[i])
                
                # Update personal best
                if value < self.p_best_values[i]:
                    self.p_best_values[i] = value
                    self.p_best_positions[i] = self.positions[i].copy()
                    
                    # Update global best
                    if value < self.g_best_value:
                        self.g_best_value = value
                        self.g_best_position = self.positions[i].copy()
            
            # Record history
            self.history.append(self.g_best_value)
        
        return self.g_best_position, self.g_best_value


def run_experiment(seed: int = 42, save_dir: str = 'results'):
    """
    Run the complete experiment comparing PSO variants.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Create environment and objective
    params = ISACParams()
    env = ISACEnvironment(params, seed=seed)
    objective = ISACObjective(env)
    
    print("=" * 60)
    print("Cell-free ISAC Beamforming Optimization with PSO")
    print("=" * 60)
    print(f"\nSystem Parameters:")
    print(f"  - Access Points (M_t): {params.M_t}")
    print(f"  - Antennas per AP (N_t): {params.N_t}")
    print(f"  - Users (U): {params.U}")
    print(f"  - Min SINR target: {params.sinr_min_db} dB")
    print(f"  - Max power per AP: {params.P_max} W")
    print(f"\nOptimization Dimension: {objective.dim}")
    
    # PSO Configuration
    config = PSOConfig(
        n_particles=30,
        n_iterations=100,
        w=0.7,
        c1=1.5,
        c2=1.5,
        w_min=0.4,
        w_max=0.9
    )
    
    # Run different variants
    variants = ['standard', 'ldw', 'constriction']
    results = {}
    
    for variant in variants:
        print(f"\n--- Running {variant.upper()} PSO ---")
        
        # Reset random seed for fair comparison
        np.random.seed(seed)
        
        optimizer = ISACPSOOptimizer(config, objective, variant=variant)
        best_pos, best_val = optimizer.run()
        
        # Get detailed metrics
        metrics = objective.get_metrics(best_pos)
        
        results[variant] = {
            'best_position': best_pos,
            'best_value': best_val,
            'history': optimizer.history,
            'metrics': metrics
        }
        
        print(f"  Best Cost: {best_val:.6f}")
        print(f"  Sensing Power: {metrics['sensing_power']:.6f}")
        print(f"  SINR (dB): {metrics['sinr_db']}")
        print(f"  SINR Constraint Satisfied: {metrics['sinr_satisfied']}")
        print(f"  Power Constraint Satisfied: {metrics['power_satisfied']}")
    
    # Plot convergence comparison
    plt.figure(figsize=(10, 6))
    for variant in variants:
        plt.plot(results[variant]['history'], label=f'{variant.upper()} PSO', linewidth=2)
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Cost (Negative Sensing Power + Penalties)', fontsize=12)
    plt.title('PSO Convergence Comparison for Cell-free ISAC Beamforming', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    convergence_path = os.path.join(save_dir, 'convergence_comparison.png')
    plt.savefig(convergence_path, dpi=150)
    print(f"\nConvergence plot saved to: {convergence_path}")
    plt.close()
    
    # Save results to text file
    results_path = os.path.join(save_dir, 'results_summary.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("Cell-free ISAC Beamforming PSO Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("System Parameters:\n")
        f.write(f"  M_t (APs): {params.M_t}\n")
        f.write(f"  N_t (Antennas/AP): {params.N_t}\n")
        f.write(f"  U (Users): {params.U}\n")
        f.write(f"  Min SINR: {params.sinr_min_db} dB\n")
        f.write(f"  Max Power/AP: {params.P_max} W\n\n")
        
        for variant in variants:
            m = results[variant]['metrics']
            f.write(f"\n{variant.upper()} PSO:\n")
            f.write(f"  Final Cost: {results[variant]['best_value']:.6f}\n")
            f.write(f"  Sensing Power: {m['sensing_power']:.6f}\n")
            f.write(f"  SINR satisfied: {m['sinr_satisfied']}\n")
            f.write(f"  Power satisfied: {m['power_satisfied']}\n")
    
    print(f"Results summary saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    results = run_experiment(seed=42, save_dir='results')
