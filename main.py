# predator_prey_rl/main.py

from utils.constants import EnvConfig
from env.environment import Environment

from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from experiments.evaluate_baselines import evaluate

# Optional: keep Phase 1 rendering demo
RUN_RENDER_DEMO = False

def phase2_baselines():
    cfg = EnvConfig(
        width=8,
        height=8,
        n_hunters=2,
        max_steps=80,
        torus=False,
        prey_policy="random",
    )

    # Important: for evaluation fairness, keep env seed fixed OR vary seed per episode.
    # We'll keep fixed seed for repeatability.
    env = Environment(cfg, seed=42)

    episodes = 300

    random_agents = [RandomAgent(seed=1), RandomAgent(seed=2)]
    greedy_agents = [GreedyAgent(), GreedyAgent()]

    r1 = evaluate(env, random_agents, name="Random", episodes=episodes)

    # Re-create env so second evaluation starts clean (same seed behavior)
    env = Environment(cfg, seed=42)
    r2 = evaluate(env, greedy_agents, name="Greedy", episodes=episodes)

    print("=== Phase 2 Results ===")
    for r in [r1, r2]:
        print(
            f"{r.name:>8} | episodes={r.episodes} | "
            f"success_rate={r.success_rate:.3f} | "
            f"avg_steps_success={r.avg_steps_success:.2f} | "
            f"avg_reward={r.avg_reward:.2f}"
        )

def phase1_render_demo():
    from render.pygame_render import PygameRenderer
    import random
    from utils.constants import ACTIONS

    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=80, torus=False, prey_policy="random")
    env = Environment(cfg, seed=42)

    obs = env.reset()
    renderer = PygameRenderer(width=env.cfg.width, height=env.cfg.height, title="Predator–Prey (Phase 1)")

    running = True
    done = False
    while running:
        running = renderer.handle_events()
        if not running:
            break

        hunter_actions = [random.choice(ACTIONS) for _ in range(env.cfg.n_hunters)]
        obs, rewards, done, info = env.step(hunter_actions)

        info_text = ""
        if done:
            info_text = str(info)

        renderer.draw(obs["hunters"], obs["prey"], obs["step"], info_text=info_text)

        if done:
            for _ in range(20):
                if not renderer.handle_events():
                    running = False
                    break
                renderer.clock.tick(renderer.cfg.fps)
            break

    renderer.close()

if __name__ == "__main__":
    if RUN_RENDER_DEMO:
        phase1_render_demo()
    else:
        phase2_baselines()
