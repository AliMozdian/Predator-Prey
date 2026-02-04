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
        """Global observation accessible to all agents."""
        assert self.prey is not None
        return {
            "hunters": [h.pos() for h in self.hunters],
            "prey": self.prey.pos(),
            "step": self.step_count,
        }

    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions, accounting for torus if enabled."""
        x1, y1 = pos1
        x2, y2 = pos2
        
        if self.cfg.torus:
            # For torus, consider wraparound
            dx = min(abs(x2 - x1), self.cfg.width - abs(x2 - x1))
            dy = min(abs(y2 - y1), self.cfg.height - abs(y2 - y1))
        else:
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
        
        return dx + dy

    def _prey_action_random(self) -> int:
        """Random prey movement."""
        return self.rng.choice(ACTIONS)

    def _prey_action_flee(self) -> int:
        """Prey flees from the nearest hunter."""
        assert self.prey is not None
        px, py = self.prey.pos()
        
        # Find nearest hunter
        min_dist = float('inf')
        nearest_hunter_pos = None
        for h in self.hunters:
            dist = self._manhattan_distance((px, py), h.pos())
            if dist < min_dist:
                min_dist = dist
                nearest_hunter_pos = h.pos()
        
        if nearest_hunter_pos is None:
            return self.rng.choice(ACTIONS)
        
        hx, hy = nearest_hunter_pos
        
        # Calculate direction away from nearest hunter
        # For each possible action, evaluate the resulting distance
        best_action = ACTIONS[0]
        best_distance = -1
        
        for action in ACTIONS:
            # Simulate the move
            from utils.constants import ACTION_TO_DELTA
            dx, dy = ACTION_TO_DELTA[action]
            nx = px + dx
            ny = py + dy
            
            # Apply boundary constraints
            if self.cfg.torus:
                nx = nx % self.cfg.width
                ny = ny % self.cfg.height
            else:
                # If move is invalid, skip it
                if not (0 <= nx < self.cfg.width and 0 <= ny < self.cfg.height):
                    continue
            
            # Calculate distance from nearest hunter after this move
            new_dist = self._manhattan_distance((nx, ny), nearest_hunter_pos)
            
            # Pick action that maximizes distance from nearest hunter
            if new_dist > best_distance:
                best_distance = new_dist
                best_action = action
        
        return best_action

    def _choose_prey_action(self) -> int:
        """Choose prey action based on configured policy."""
        if self.cfg.prey_policy == "random":
            return self._prey_action_random()
        elif self.cfg.prey_policy == "flee":
            return self._prey_action_flee()
        else:
            raise ValueError(f"Unknown prey_policy: {self.cfg.prey_policy}")

    def step(self, hunter_actions: List[int]) -> Tuple[Dict[str, Any], List[float], bool, Dict[str, Any]]:
        """
        All hunters move simultaneously.
        Prey moves after hunters.
        Episode ends if any hunter is on prey cell OR max_steps reached.
        """
        if self.done:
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
            rewards = self._compute_capture_rewards(captured_by)
            self.done = True
            self.info = {"capture": True, "captured_by": captured_by, "step": self.step_count}
            return self.get_obs(), rewards, True, self.info

        # 3) Move prey
        prey_action = self._choose_prey_action()
        self.prey.move(prey_action, self.cfg.width, self.cfg.height, self.cfg.torus)

        # 4) Check capture again (if prey moved into a hunter cell)
        captured_by = self._check_capture()
        if captured_by is not None:
            rewards = self._compute_capture_rewards(captured_by)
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

    def _compute_capture_rewards(self, captured_by: int) -> List[float]:
        """
        Compute rewards based on reward mode:
        - cooperative: all hunters get capture_reward
        - selfish: only the capturing hunter gets capture_reward, others get 0
        """
        rewards = []
        for i in range(self.cfg.n_hunters):
            if self.cfg.reward_mode == "cooperative":
                rewards.append(self.cfg.capture_reward)
            elif self.cfg.reward_mode == "selfish":
                if i == captured_by:
                    rewards.append(self.cfg.capture_reward)
                else:
                    rewards.append(0.0)
            else:
                raise ValueError(f"Unknown reward_mode: {self.cfg.reward_mode}")
        return rewards
