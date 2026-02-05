# Grid size, actions, colors, hyperparameters
# predator_prey_rl/utils/constants.py

from dataclasses import dataclass

# Action mapping (matches the doc style, and we keep STAY)
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3
STAY = 4

ACTIONS = [UP, RIGHT, DOWN, LEFT, STAY]

# Move deltas: (dx, dy)
ACTION_TO_DELTA = {
    UP: (0, -1),
    RIGHT: (1, 0),
    DOWN: (0, 1),
    LEFT: (-1, 0),
    STAY: (0, 0),
}

@dataclass
class EnvConfig:
    width: int = 8
    height: int = 8
    n_hunters: int = 2
    max_steps: int = 100

    # Boundary type
    torus: bool = False

    # Prey behavior: "random" or "flee"
    prey_policy: str = "random"

    # Reward mode: "cooperative" or "selfish"
    reward_mode: str = "cooperative"

    # Rewards
    step_penalty: float = -0.01
    capture_reward: float = 1.0
