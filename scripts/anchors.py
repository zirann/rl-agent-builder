"""Measure each environment's lower score anchor: the best state-ignoring policy.

Candidates: uniform random, and every constant action (Box: low, zero, high). Mean return over
N episodes with seeds 0..N-1. The registry stores these numbers; tests/test_tasks.py rechecks them.
"""
import json
import sys

from rlab.envs import ENVS, measure_floor

if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(json.dumps({key: measure_floor(spec.id, spec.kwargs, spec.max_episode_steps, episodes)
                      for key, spec in ENVS.items()}, indent=1))
