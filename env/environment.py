# Hunter & Prey classes (positions, movement)
# predator_prey_rl/env/environment.py

from __future__ import annotations
import random
from typing import List, Tuple, Dict, Any

from env.entities import Hunter, Prey
from utils.constants import EnvConfig, ACTIONS

class Environment:
    def __init__(self, config: EnvConfig, seed: int | None = None):
        self.cfg = config
        self.rng = random.Random(seed)

        self.hunters: List[Hunter] = []
        self.prey: Prey | None = None

        self.step_count: int = 0
        self.done: bool = False
        self.info: Dict[str, Any] = {}

    def reset(self) -> Dict[str, Any]:
        """Randomly place hunters + prey in distinct cells."""
        self.step_count = 0
        self.done = False
        self.info = {}

        used = set()

        def sample_empty_cell() -> Tuple[int, int]:
            while True:
                x = self.rng.randrange(self.cfg.width)
                y = self.rng.randrange(self.cfg.height)
                if (x, y) not in used:
                    used.add((x, y))
                    return x, y

        self.hunters = []
        for i in range(self.cfg.n_hunters):
            x, y = sample_empty_cell()
            self.hunters.append(Hunter(x=x, y=y, hunter_id=i))

        px, py = sample_empty_cell()
        self.prey = Prey(x=px, y=py)

        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Phase 1: global observation (simple). Later we’ll make local states."""
        assert self.prey is not None
        return {
            "hunters": [h.pos() for h in self.hunters],
            "prey": self.prey.pos(),
            "step": self.step_count,
        }

    def _prey_action_random(self) -> int:
        return self.rng.choice(ACTIONS)

    def _choose_prey_action(self) -> int:
        # Phase 1: random prey only
        return self._prey_action_random()

    def step(self, hunter_actions: List[int]) -> Tuple[Dict[str, Any], List[float], bool, Dict[str, Any]]:
        """
        All hunters move simultaneously (we apply sequentially but with no collisions logic yet).
        Prey moves after hunters (simple + consistent).
        Episode ends if any hunter is on prey cell OR max_steps reached.
        """
        if self.done:
            # If someone calls step after done, just return current state
            return self.get_obs(), [0.0] * self.cfg.n_hunters, True, {"msg": "episode_done"}

        assert self.prey is not None
        if len(hunter_actions) != self.cfg.n_hunters:
            raise ValueError(f"Expected {self.cfg.n_hunters} actions, got {len(hunter_actions)}")

        self.step_count += 1

        # 1) Move hunters
        for h, a in zip(self.hunters, hunter_actions):
            h.move(a, self.cfg.width, self.cfg.height, self.cfg.torus)

        # 2) Check capture (after hunters move)
        captured_by = self._check_capture()
        if captured_by is not None:
            rewards = [self.cfg.capture_reward] * self.cfg.n_hunters
            # plus optional step penalty (your choice). Keep it simple: (^_^Ali^_^: I comment it out for now)
            # rewards = [r + self.cfg.step_penalty for r in rewards]

            self.done = True
            self.info = {"capture": True, "captured_by": captured_by, "step": self.step_count}
            return self.get_obs(), rewards, True, self.info

        # 3) Move prey
        prey_action = self._choose_prey_action()
        self.prey.move(prey_action, self.cfg.width, self.cfg.height, self.cfg.torus)

        # 4) Check capture again (if prey moved into a hunter cell)
        captured_by = self._check_capture()
        if captured_by is not None:
            rewards = [self.cfg.capture_reward] * self.cfg.n_hunters
            # rewards = [r + self.cfg.step_penalty for r in rewards]

            self.done = True
            self.info = {"capture": True, "captured_by": captured_by, "step": self.step_count}
            return self.get_obs(), rewards, True, self.info

        # 5) Time limit
        if self.step_count >= self.cfg.max_steps:
            self.done = True
            rewards = [self.cfg.step_penalty] * self.cfg.n_hunters
            self.info = {"capture": False, "timeout": True, "step": self.step_count}
            return self.get_obs(), rewards, True, self.info

        # Normal step (no capture yet)
        rewards = [self.cfg.step_penalty] * self.cfg.n_hunters
        return self.get_obs(), rewards, False, {"capture": False}

    def _check_capture(self) -> int | None:
        """Return hunter_id who captured, else None."""
        assert self.prey is not None
        px, py = self.prey.pos()
        for h in self.hunters:
            if (h.x, h.y) == (px, py):
                return h.hunter_id
        return None
