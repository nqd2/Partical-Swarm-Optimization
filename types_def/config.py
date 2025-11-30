from dataclasses import dataclass
from typing import List

@dataclass
class PSOConfig:
    n_particles: int = 30
    n_iterations: int = 100
    w: float = 0.7
    c1: float = 1.4
    c2: float = 1.4
    bounds: List[float] = None
    max_velocity: float = 0.5
    trail_length: int = 20
    frames_per_step: int = 10
    stability_patience: int = 15
    
    # --- NEW: Store current running mode name ---
    func_name: str = 'sphere' 

    def __post_init__(self):
        if self.bounds is None:
            self.bounds = [-10, 10]