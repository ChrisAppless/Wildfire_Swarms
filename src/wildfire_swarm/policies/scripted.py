"""Hand-coded baseline policy, for comparison against trained controllers."""
import numpy as np
from ..env.wildfire_env import TANK, FIRE, WATER


class ScriptedPolicy:
    """Greedy baseline: fly to the nearest fire and drop, refilling when low."""

    # One instance per drone -- it keeps refill hysteresis state.

    def __init__(self, max_speed, decision_dt=15.0, drop_within_m=150.0,
                 refill_below=0.1):
        """Configure the drop range and the tank level that triggers a refill."""
        self.max_speed = max_speed
        self.decision_dt = decision_dt
        self.drop_within = drop_within_m
        self.refill_below = refill_below
        self._refilling = False

    def act(self, obs):
        """Map an observation to [desired vx, desired vy, drop intent]."""
        tank = obs[TANK]
        if tank < self.refill_below:
            self._refilling = True
        elif tank > 0.95:
            self._refilling = False

        target = obs[WATER] if self._refilling else obs[FIRE]
        dist = float(target[2]) * self.max_speed * 60.0   # flight min -> metres
        # Slow enough to arrive near the target in one decision instead of
        # crossing a narrow lake or orbiting a frontier cell at full speed.
        speed = min(dist / (self.max_speed * self.decision_dt), 1.0)
        desired_velocity = target[:2] * speed

        if self._refilling:
            drop = 0.0
        else:
            drop = 1.0 if dist < self.drop_within else 0.0
        return np.array([desired_velocity[0], desired_velocity[1], drop],
                        dtype=np.float32)
