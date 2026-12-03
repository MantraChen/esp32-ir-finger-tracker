"""Velocity- and uncertainty-adaptive critically damped spring filter."""
import numpy as np


class VelocityAdaptiveSpring:
    """
    Critically-damped spring filter combining uncertainty damping + fast-motion velocity boost.
    Rock-steady during static holds and snappy with zero lag during fast finger flicks.
    """

    def __init__(
        self,
        omega_base: float = 28.0,
        omega_min: float = 10.0,
        omega_max: float = 48.0,
        sigma_gain: float = 0.18,
        vel_gain: float = 1.2,
        jump_deadzone: float = 3.0,
        zeta: float = 1.0,
    ):
        self.omega_base = omega_base
        self.omega_min = omega_min
        self.omega_max = omega_max
        self.sigma_gain = sigma_gain
        self.vel_gain = vel_gain
        self.jump_deadzone = jump_deadzone
        self.zeta = zeta
        self.x = None
        self.v = None

    def reset(self):
        self.x = None
        self.v = None

    def step(self, target: np.ndarray, sigma: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
        if self.x is None:
            self.x = target.astype(np.float64).copy()
            self.v = np.zeros_like(self.x)
            return self.x.astype(np.float32)

        dt = min(max(dt, 1e-4), 0.05)
        tgt = target.astype(np.float64)
        sig = np.clip(sigma.astype(np.float64), 0.8, 25.0)
        jump = np.abs(tgt - self.x)
        omega = np.clip(
            (self.omega_base + self.vel_gain * np.maximum(0.0, jump - self.jump_deadzone))
            / (1.0 + self.sigma_gain * sig),
            self.omega_min,
            self.omega_max,
        )
        h = dt / 4.0
        for _ in range(4):
            a = (omega * omega) * (tgt - self.x) - (2.0 * self.zeta * omega) * self.v
            self.v += a * h
            self.x += self.v * h
        return self.x.astype(np.float32)
