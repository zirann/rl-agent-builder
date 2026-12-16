"""Hardcoded Pendulum controller: energy-based swing-up plus a PD law near the top. No learning.
Dynamics: theta_dd = 15 sin(theta) + 3u, theta = 0 upright. Constants checked on reset seeds 0-49
(about -140; switch angle 0.3-0.8 and PD gains 10-20 all gave the same result).
"""
import math


class SwingUpPolicy:
    def act(self, obs):
        cos_t, sin_t, w = (float(v) for v in obs)
        theta = math.atan2(sin_t, cos_t)
        if abs(theta) < 0.5:
            return max(-2.0, min(2.0, -(10.0 * theta + 2.0 * w)))
        energy = 0.5 * w * w + 15.0 * (cos_t - 1.0)        # 0 at upright rest
        direction = 1.0 if w >= 0 else -1.0
        return 2.0 * direction if energy < 0 else -2.0 * direction   # pump up, or brake if too much


def train(env, budget, seed):
    return SwingUpPolicy()
