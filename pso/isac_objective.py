"""
ISAC Objective Function for PSO optimization.
"""

import numpy as np
from pso.isac_env import ISACEnvironment, ISACParams


class ISACObjective:
    """
    Objective function for the Cell-free ISAC beamforming problem.
    
    Goal: Maximize Sensing Power subject to:
        - Minimum SINR constraint for each user
        - Per-AP power constraint
    
    Since PSO minimizes, we return negative sensing power + penalties.
    """
    
    def __init__(self, env: ISACEnvironment = None, seed: int = None):
        if env is None:
            params = ISACParams()
            env = ISACEnvironment(params, seed=seed)
        self.env = env
        self.dim = env.get_dim()
        self.default_bounds = env.get_bounds()
        
        # Penalty weights
        self.sinr_penalty_weight = 100.0
        self.power_penalty_weight = 50.0
    
    def __call__(self, x: np.ndarray) -> float:
        """
        Evaluate the objective function at point x.
        
        Args:
            x: (dim,) array of optimization variables [alpha_1, ..., alpha_U, beta]
        
        Returns:
            cost: Negative sensing power + constraint violation penalties.
        """
        # Decode beamforming matrix
        W = self.env.decode_beamformer(x)
        
        # Calculate metrics
        sinr = self.env.calculate_sinr(W)
        sensing_power = self.env.calculate_sensing_power(W)
        per_ap_power = self.env.calculate_per_ap_power(W)
        
        # Objective: Maximize sensing power (so minimize negative)
        objective = -sensing_power
        
        # Penalty for SINR violation
        sinr_penalty = 0
        for u in range(self.env.p.U):
            if sinr[u] < self.env.p.sinr_min:
                # Quadratic penalty for violation
                violation = (self.env.p.sinr_min - sinr[u]) / self.env.p.sinr_min
                sinr_penalty += violation ** 2
        
        # Penalty for per-AP power violation
        power_penalty = 0
        for m in range(self.env.p.M_t):
            if per_ap_power[m] > self.env.p.P_max:
                violation = (per_ap_power[m] - self.env.p.P_max) / self.env.p.P_max
                power_penalty += violation ** 2
        
        # Total cost
        cost = objective + self.sinr_penalty_weight * sinr_penalty + self.power_penalty_weight * power_penalty
        
        return cost
    
    def get_metrics(self, x: np.ndarray) -> dict:
        """
        Get detailed metrics for a given solution.
        
        Returns a dictionary with sensing power, SINR values, and power values.
        """
        W = self.env.decode_beamformer(x)
        sinr = self.env.calculate_sinr(W)
        sensing_power = self.env.calculate_sensing_power(W)
        per_ap_power = self.env.calculate_per_ap_power(W)
        
        return {
            'sensing_power': sensing_power,
            'sinr': sinr,
            'sinr_db': 10 * np.log10(sinr + 1e-10),
            'per_ap_power': per_ap_power,
            'sinr_satisfied': np.all(sinr >= self.env.p.sinr_min),
            'power_satisfied': np.all(per_ap_power <= self.env.p.P_max),
        }
