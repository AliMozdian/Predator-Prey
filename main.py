# predator_prey_rl/main.py

from utils.constants import EnvConfig
from env.environment import Environment

# Phase 2
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from experiments.evaluate_baselines import evaluate

# Phase 3
from experiments.train_qlearning import train_qlearning, evaluate_greedy

RUN_PHASE = 3  # set to 2 or 3

def run_phase2():
    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=80, torus=False, prey_policy="random")
    episodes = 300

    env = Environment(cfg, seed=42)
    r1 = evaluate(env, [RandomAgent(seed=1), RandomAgent(seed=2)], name="Random", episodes=episodes)

    env = Environment(cfg, seed=42)
    r2 = evaluate(env, [GreedyAgent(), GreedyAgent()], name="Greedy", episodes=episodes)

    print("=== Phase 2 Results ===")
    for r in [r1, r2]:
        print(f"{r.name:>8} | episodes={r.episodes} | success_rate={r.success_rate:.3f} | avg_steps_success={r.avg_steps_success:.2f} | avg_reward={r.avg_reward:.2f}")

def run_phase3():
    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=80, torus=False, prey_policy="random")

    # Train
    env = Environment(cfg, seed=42)
    agents = train_qlearning(env, episodes=5000)

    # Evaluate greedy policy (epsilon=0)
    env = Environment(cfg, seed=999)  # different seed for evaluation
    stats = evaluate_greedy(env, agents, episodes=300)

    print("\n=== Phase 3 Q-Learning Evaluation (Greedy) ===")
    print(f"episodes={stats.episodes} | success_rate={stats.success_rate:.3f} | avg_steps_success={stats.avg_steps_success:.2f} | avg_reward={stats.avg_reward:.2f}")

if __name__ == "__main__":
    if RUN_PHASE == 2:
        run_phase2()
    elif RUN_PHASE == 3:
        run_phase3()
    else:
        raise ValueError("Set RUN_PHASE to 2 or 3")
