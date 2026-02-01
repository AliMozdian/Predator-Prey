# Gridworld logic (step, reset, rewards)
# predator_prey_rl/env/entities.py

from dataclasses import dataclass
from typing import Tuple
from utils.constants import ACTION_TO_DELTA

@dataclass
class Entity:
    x: int
    y: int

    def pos(self) -> Tuple[int, int]:
        return (self.x, self.y)

    def move(self, action: int, width: int, height: int, torus: bool) -> None:
        dx, dy = ACTION_TO_DELTA[action]
        nx = self.x + dx
        ny = self.y + dy

        if torus:
            self.x = nx % width
            self.y = ny % height
            return

        # Hard walls
        if 0 <= nx < width and 0 <= ny < height:
            self.x, self.y = nx, ny
        # else: invalid move => stay in place (do nothing)


@dataclass
class Hunter(Entity):
    hunter_id: int = 0


@dataclass
class Prey(Entity):
    pass
