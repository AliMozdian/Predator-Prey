# predator_prey_rl/main.py

import random

from utils.constants import EnvConfig, ACTIONS
from env.environment import Environment
from render.pygame_render import PygameRenderer


def run_episode_with_pygame(env: Environment) -> None:
    obs = env.reset()

    renderer = PygameRenderer(width=env.cfg.width, height=env.cfg.height, title="Predator–Prey (Phase 1)")
    running = True

    while running:
        running = renderer.handle_events()
        if not running:
            break

        # Random hunters (Phase 1 is only environment + render)
        hunter_actions = [random.choice(ACTIONS) for _ in range(env.cfg.n_hunters)]

        obs, rewards, done, info = env.step(hunter_actions)

        info_text = ""
        if done:
            if info.get("capture"):
                info_text = f"CAPTURED by hunter {info.get('captured_by')}  | rewards={rewards}"
            elif info.get("timeout"):
                info_text = f"TIMEOUT | rewards={rewards}"

        renderer.draw(
            hunters=obs["hunters"],
            prey=obs["prey"],
            step=obs["step"],
            info_text=info_text,
        )

        if done:
            # Pause briefly at end so you can see the final state
            # (still exits cleanly with ESC or window close)
            for _ in range(20):
                if not renderer.handle_events():
                    running = False
                    break
                renderer.clock.tick(renderer.cfg.fps)
            break

    renderer.close()


if __name__ == "__main__":
    cfg = EnvConfig(
        width=8,
        height=8,
        n_hunters=2,
        max_steps=80,
        torus=False,
        prey_policy="random",
    )
    env = Environment(cfg, seed=42)
    run_episode_with_pygame(env)
