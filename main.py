# Entry point (run experiments)
# predator_prey_rl/main.py

import random
from utils.constants import EnvConfig, ACTIONS
from env.environment import Environment

def run_one_episode(env: Environment, render_text: bool = True) -> None:
    obs = env.reset()
    done = False

    if render_text:
        print("RESET:", obs)

    while not done:
        # Phase 1: hunters are random (baseline)
        hunter_actions = [random.choice(ACTIONS) for _ in range(env.cfg.n_hunters)]

        obs, rewards, done, info = env.step(hunter_actions)

        if render_text:
            print(f"step={obs['step']} hunters={obs['hunters']} prey={obs['prey']} rewards={rewards} info={info}")

    print("EPISODE DONE:", info)

if __name__ == "__main__":
    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=50, torus=False, prey_policy="random")
    env = Environment(cfg, seed=42)
    run_one_episode(env, render_text=True)
