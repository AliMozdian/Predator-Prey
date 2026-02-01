# Baseline (Phase 2)
# predator_prey_rl/agents/random_agent.py

import random
from utils.constants import ACTIONS

class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, obs, hunter_index: int) -> int:
        return self.rng.choice(ACTIONS)
