"""
Cell-free ISAC Environment:
Simulates a Cell-free Massive MIMO system with Integrated Sensing and Communication (ISAC).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ISACParams:
    """Parameters for the Cell-free ISAC system."""
    M_t: int = 2            # Number of Access Points (APs)
    N_t: int = 16           # Number of antennas per AP
    U: int = 5              # Number of users (communication)
    T: int = 1              # Number of targets (sensing)
    
    P_max: float = 1.0      # Max transmit power per AP (Watts)
    sinr_min_db: float = 10.0  # Min SINR target for users (dB)
    
    sigma_sq_ue: float = 1e-12  # User receiver noise power (W)
    sigma_sq_radar: float = 1e-10  # Radar receiver noise power (W)
    
    # Geometry (2D positions in meters)
    ap_positions: np.ndarray = field(default_factory=lambda: np.array([[-50, 0], [50, 0]]))
    target_position: np.ndarray = field(default_factory=lambda: np.array([0, 200]))
    user_positions: np.ndarray = None  # Will be randomly generated if None
    
    carrier_freq: float = 3e9  # 3 GHz carrier frequency
    
    def __post_init__(self):
        if self.user_positions is None:
            # Random user positions within [-100, 100] x [0, 50]
            self.user_positions = np.random.uniform(
                low=[-100, 10], high=[100, 50], size=(self.U, 2)
            )
        self.sinr_min = 10 ** (self.sinr_min_db / 10)


class ISACEnvironment:
    """
    Cell-free ISAC Environment.
    
    Models the channel from multiple APs to multiple users and a radar target.
    Provides methods to calculate SINR and Sensing SNR given beamforming vectors.
    """
    
    def __init__(self, params: ISACParams = None, seed: int = None):
        if seed is not None:
            np.random.seed(seed)
        
        self.params = params if params else ISACParams()
        self.p = self.params  # Alias
        
        # Total number of antennas across all APs
        self.N_total = self.p.M_t * self.p.N_t
        
        # Generate channels
        self._generate_channels()
        
        # Pre-compute baseline beamformers
        self._compute_baseline_beamformers()
    
    def _generate_channels(self):
        """
        Generate channel matrices H and sensing steering vectors a.
        
        H[u] is the (N_total,) complex channel vector from all APs to user u.
        a is the (N_total,) complex steering vector towards the target.
        """
        # Communication channels (Rayleigh fading with path loss)
        self.H = np.zeros((self.p.U, self.N_total), dtype=np.complex128)
        for u in range(self.p.U):
            for m in range(self.p.M_t):
                dist = np.linalg.norm(self.p.user_positions[u] - self.p.ap_positions[m])
                path_loss = (3e8 / (4 * np.pi * self.p.carrier_freq * max(dist, 1))) ** 2
                start_idx = m * self.p.N_t
                end_idx = (m + 1) * self.p.N_t
                h_small = (np.random.randn(self.p.N_t) + 1j * np.random.randn(self.p.N_t)) / np.sqrt(2)
                self.H[u, start_idx:end_idx] = np.sqrt(path_loss) * h_small
        
        # Radar steering vector (ULA assumption for each AP)
        self.a = np.zeros(self.N_total, dtype=np.complex128)
        wavelength = 3e8 / self.p.carrier_freq
        d = wavelength / 2  # Element spacing
        
        for m in range(self.p.M_t):
            direction = self.p.target_position - self.p.ap_positions[m]
            angle = np.arctan2(direction[1], direction[0])  # Angle from broadside
            
            start_idx = m * self.p.N_t
            for n in range(self.p.N_t):
                phase = 2 * np.pi * d * n * np.sin(angle) / wavelength
                self.a[start_idx + n] = np.exp(1j * phase)
        
        # Normalize steering vector
        self.a = self.a / np.linalg.norm(self.a)
    
    def _compute_baseline_beamformers(self):
        """
        Compute baseline beamformers:
        - w_comm: Communication-only beamformers (Matched Filter / MRT)
        - w_sens: Sensing-only beamformer (Matched to steering vector)
        """
        # Communication: Matched Filter (MRT) for each user
        self.w_comm = np.zeros((self.p.U, self.N_total), dtype=np.complex128)
        for u in range(self.p.U):
            w = self.H[u].conj()  # Matched filter
            self.w_comm[u] = w / (np.linalg.norm(w) + 1e-10)
        
        # Sensing: Matched to steering vector
        self.w_sens = self.a.conj() / (np.linalg.norm(self.a) + 1e-10)
    
    def decode_beamformer(self, x: np.ndarray) -> np.ndarray:
        """
        Decode a low-dimensional parameter vector x into a beamforming matrix.
        
        x is structured as:
        - x[0:U]: alpha values for each user (power weights)
        - x[U]: beta value (sensing/comm trade-off)
        
        Returns:
            W: (U+1, N_total) complex beamforming matrix
               Rows 0:U are communication beamformers.
               Row U is the sensing-only beamformer.
        """
        alpha = np.clip(x[:self.p.U], 0, 1)  # Power allocation to users
        beta = np.clip(x[self.p.U], 0, 1)     # Sensing/Comm trade-off
        
        W = np.zeros((self.p.U + 1, self.N_total), dtype=np.complex128)
        
        # Communication beamformers (scaled by alpha and blended with sensing)
        for u in range(self.p.U):
            comm_part = self.w_comm[u]
            sens_part = self.w_sens
            # Blend: more beta = more sensing influence
            W[u] = np.sqrt(alpha[u]) * ((1 - beta) * comm_part + beta * sens_part)
            W[u] = W[u] / (np.linalg.norm(W[u]) + 1e-10) * np.sqrt(alpha[u])
        
        # Sensing-dedicated beam (remaining power)
        remaining_power = 1 - np.sum(alpha)
        if remaining_power > 0:
            W[self.p.U] = np.sqrt(remaining_power) * self.w_sens
        
        return W
    
    def calculate_sinr(self, W: np.ndarray) -> np.ndarray:
        """
        Calculate SINR for each user given beamforming matrix W.
        
        SINR_u = |h_u^H w_u|^2 / (sum_{k!=u} |h_u^H w_k|^2 + sigma^2)
        
        Returns:
            sinr: (U,) array of SINR values for each user.
        """
        sinr = np.zeros(self.p.U)
        
        for u in range(self.p.U):
            h_u = self.H[u]
            
            # Signal power
            signal_power = np.abs(np.vdot(h_u, W[u])) ** 2
            
            # Interference power (from other beams including sensing beam)
            interference = 0
            for k in range(W.shape[0]):
                if k != u:
                    interference += np.abs(np.vdot(h_u, W[k])) ** 2
            
            # SINR
            sinr[u] = signal_power / (interference + self.p.sigma_sq_ue)
        
        return sinr
    
    def calculate_sensing_power(self, W: np.ndarray) -> float:
        """
        Calculate sensing power (proportional to Sensing SNR).
        
        Sensing Power = ||a^H W||^2 = sum_b |a^H w_b|^2
        
        This represents total power directed towards the target.
        """
        sensing_power = 0
        for b in range(W.shape[0]):
            sensing_power += np.abs(np.vdot(self.a, W[b])) ** 2
        return sensing_power
    
    def calculate_per_ap_power(self, W: np.ndarray) -> np.ndarray:
        """
        Calculate total transmit power at each AP.
        
        Returns:
            power: (M_t,) array of power values for each AP.
        """
        power = np.zeros(self.p.M_t)
        for m in range(self.p.M_t):
            start_idx = m * self.p.N_t
            end_idx = (m + 1) * self.p.N_t
            for b in range(W.shape[0]):
                power[m] += np.linalg.norm(W[b, start_idx:end_idx]) ** 2
        return power
    
    def get_dim(self) -> int:
        """Return the dimension of the optimization variable."""
        return self.p.U + 1  # alpha for each user + beta
    
    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return lower and upper bounds for the optimization variable."""
        dim = self.get_dim()
        lower = np.zeros(dim)
        upper = np.ones(dim)
        return lower, upper
