# Q-Learning agent (Phase 3)
# predator_prey_rl/agents/q_agent.py

from __future__ import annotations
import numpy as np
import random
from dataclasses import dataclass
from utils.constants import ACTIONS

@dataclass
class QConfig:
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon: float = 0.2
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999  # multiply epsilon each episode


class QAgent:
    def __init__(self, n_states: int = 9, n_actions: int = 5, cfg: QConfig | None = None, seed: int | None = None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.cfg = cfg or QConfig()
        self.rng = random.Random(seed)

        # Q-table: (num_states, num_actions)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float32)

    def act(self, state: int, training: bool = True) -> int:
        eps = self.cfg.epsilon if training else 0.0
        if self.rng.random() < eps:
            return self.rng.choice(ACTIONS)

        # greedy (tie-break randomly)
        q = self.Q[state]
        max_q = np.max(q)
        best_actions = np.flatnonzero(q == max_q)
        return int(self.rng.choice(best_actions))

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        alpha = self.cfg.alpha
        gamma = self.cfg.gamma

        target = r
        if not done:
            target = r + gamma * float(np.max(self.Q[s2]))

        self.Q[s, a] = (1 - alpha) * self.Q[s, a] + alpha * target

    def decay_epsilon(self) -> None:
        self.cfg.epsilon = max(self.cfg.epsilon_min, self.cfg.epsilon * self.cfg.epsilon_decay)

    def save(self, path: str) -> None:
        np.savez(path, Q=self.Q)

    @staticmethod
    def load(path: str, cfg: QConfig | None = None) -> "QAgent":
        data = np.load(path)
        agent = QAgent(cfg=cfg)
        agent.Q = data["Q"]
        return agent
