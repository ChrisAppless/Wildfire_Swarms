"""2D point-mass drone with a water tank."""
from dataclasses import dataclass
import numpy as np

DROP_TRIGGER = 0.5


@dataclass(frozen=True)
class DroneConfig:
    """Physical limits and tank parameters, shared by all drones."""
    max_accel: float = 3.0         # m/s^2
    max_speed: float = 15.0        # m/s
    tank_capacity: float = 600.0   # litres
    max_flow: float = 20.0         # litres/s at drop command 1.0
    refill_rate: float = 40.0      # litres/s while not dropping over water
    drop_radius_m: float = 45.0    # radius of the wetted disk while dropping
    soak_coeff: float = 20.0       # moisture (kg/kg) added per litre/m^2 dropped


class Drone:
    """Point mass tracking a desired velocity, with a refillable water tank."""

    def __init__(self, cfg, x, y):
        """Spawn at (x, y) metres, at rest, with a full tank."""
        self.cfg = cfg
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.zeros(2)
        self.tank = cfg.tank_capacity
        self.refilling = False

    def step(self, desired_vx, desired_vy, dt, extent):
        """Track a normalised desired velocity through an acceleration limit."""
        command = np.clip([desired_vx, desired_vy], -1.0, 1.0)
        command_norm = np.hypot(*command)
        if command_norm > 1.0:
            command /= command_norm
        desired = command * self.cfg.max_speed

        delta = desired - self.vel
        delta_speed = np.hypot(*delta)
        max_delta = self.cfg.max_accel * dt
        if delta_speed > max_delta:
            delta *= max_delta / delta_speed
        self.vel += delta

        speed = np.hypot(*self.vel)
        if speed > self.cfg.max_speed:
            self.vel *= self.cfg.max_speed / speed
        self.pos += self.vel * dt
        for i in (0, 1):
            if not 0.0 <= self.pos[i] <= extent[i]:
                self.pos[i] = np.clip(self.pos[i], 0.0, extent[i])
                self.vel[i] = 0.0

    def pump(self, drop, dt, over_water):
        """Drop only on strong intent; otherwise refill automatically."""
        intensity = drop_intensity(drop)
        if intensity > 0.0:
            if self.tank > 0.0:
                dropped = min(
                    self.tank, intensity * self.cfg.max_flow * dt)
                self.tank -= dropped
                return dropped
            # Intentional drop commands block automatic refilling.
            return 0.0
        if over_water:
            self.tank = min(
                self.cfg.tank_capacity, self.tank + self.cfg.refill_rate * dt)
        return 0.0


def drop_intensity(command):
    """Map a [-1, 1] action to pump intensity after a high off-zone."""
    command = float(np.clip(command, -1.0, 1.0))
    if command <= DROP_TRIGGER:
        return 0.0
    return (command - DROP_TRIGGER) / (1.0 - DROP_TRIGGER)
