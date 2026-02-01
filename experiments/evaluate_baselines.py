# predator_prey_rl/experiments/evaluate_baselines.py

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any

from env.environment import Environment

@dataclass
class EvalResult:
    name: str
    episodes: int
    success_rate: float
    avg_steps_success: float
    avg_reward: float

def run_episode(env: Environment, agents) -> Dict[str, Any]:
    obs = env.reset()
    done = False
    total_rewards = [0.0] * env.cfg.n_hunters

    while not done:
        actions = [agents[i].act(obs, i) for i in range(env.cfg.n_hunters)]
        obs, rewards, done, info = env.step(actions)
        for i in range(env.cfg.n_hunters):
            total_rewards[i] += rewards[i]

    # Return episode summary
    return {
        "capture": bool(info.get("capture")),
        "steps": obs["step"],
        "total_reward_team": sum(total_rewards),
        "info": info,
    }

def evaluate(env: Environment, agents, name: str, episodes: int = 200) -> EvalResult:
    successes = 0
    steps_success = []
    rewards = []

    for _ in range(episodes):
        ep = run_episode(env, agents)
        rewards.append(ep["total_reward_team"])
        if ep["capture"]:
            successes += 1
            steps_success.append(ep["steps"])

    success_rate = successes / episodes
    avg_steps_success = (sum(steps_success) / len(steps_success)) if steps_success else float("inf")
    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0

    return EvalResult(
        name=name,
        episodes=episodes,
        success_rate=success_rate,
        avg_steps_success=avg_steps_success,
        avg_reward=avg_reward,
    )
