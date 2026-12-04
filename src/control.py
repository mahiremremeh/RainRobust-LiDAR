"""Map-assisted control in CARLA's local x-forward, y-right coordinates."""

import math
import numpy as np


class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.previous = None

    def step(self, error, dt):
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("Expected a positive finite timestep")
        derivative = 0 if self.previous is None else (error - self.previous) / dt
        self.previous = error
        candidate = self.integral + error * dt
        output = self.kp * error + self.ki * candidate + self.kd * derivative
        if abs(output) <= 1 or error * output <= 0:
            self.integral = candidate
        return float(np.clip(output, -1, 1))


def pursuit(target, wheelbase, max_angle):
    x, y = target[:2]
    length_squared = x * x + y * y
    if length_squared < 1e-8:
        return 0.0
    return float(
        np.clip(math.atan2(2 * wheelbase * y, length_squared) / max_angle, -1, 1)
    )
