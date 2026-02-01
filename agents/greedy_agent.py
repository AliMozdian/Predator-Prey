# predator_prey_rl/agents/greedy_agent.py

from utils.constants import UP, RIGHT, DOWN, LEFT, STAY

def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

class GreedyAgent:
    """
    Baseline: always move to reduce Manhattan distance to prey.
    (Works for hard-walls grid; torus will come later.)
    """
    def act(self, obs, hunter_index: int) -> int:
        hunters = obs["hunters"]
        prey = obs["prey"]
        hx, hy = hunters[hunter_index]

        # Candidate moves (action -> new pos)
        candidates = [
            (UP, (hx, hy - 1)),
            (RIGHT, (hx + 1, hy)),
            (DOWN, (hx, hy + 1)),
            (LEFT, (hx - 1, hy)),
            (STAY, (hx, hy)),
        ]

        # Keep only valid moves (hard walls)
        w = None
        h = None
        # We don't have width/height in obs, so we rely on the fact that invalid moves
        # will be handled by env (stay). To keep it simple, we just pick the best
        # by assuming moves are valid-ish; env will clamp.
        # If you want strict validity, we can pass env.cfg into agent.

        best_action = STAY
        best_dist = manhattan((hx, hy), prey)

        for action, (nx, ny) in candidates:
            dist = manhattan((nx, ny), prey)
            if dist < best_dist:
                best_dist = dist
                best_action = action

        return best_action
