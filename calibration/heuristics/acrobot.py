"""Hardcoded Acrobot controller: apply torque in the direction of the second joint's velocity.
Joint 2 was picked on reset seeds 0-49 (joint 2: -85.0; joint 1: -500, never reaches the goal). No learning.
"""


class JointVelocityPolicy:
    def act(self, obs):
        return 2 if obs[5] > 0 else 0          # obs[5] = theta2_dot; 2 = +1 torque, 0 = -1 torque


def train(env, budget, seed):
    return JointVelocityPolicy()
