# Training loop & metrics
# predator_prey_rl/experiments/train_qlearning.py

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np

from env.environment import Environment
from agents.q_agent import QAgent, QConfig
from utils.state import state_from_obs


@dataclass
class TrainStats:
    episodes: int
    success_rate: float
    avg_steps_success: float
    avg_reward: float


def train_qlearning(env: Environment, episodes: int = 5000, seed_offset: int = 0) -> List[QAgent]:
    # One Q-agent per hunter (independent learners)
    agents = [QAgent(cfg=QConfig(), seed=100 + i + seed_offset) for i in range(env.cfg.n_hunters)]

    successes = 0
    steps_success = []
    ep_rewards = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward_team = 0.0

        while not done:
            states = [state_from_obs(obs, i) for i in range(env.cfg.n_hunters)]
            actions = [agents[i].act(states[i], training=True) for i in range(env.cfg.n_hunters)]

            next_obs, rewards, done, info = env.step(actions)
            next_states = [state_from_obs(next_obs, i) for i in range(env.cfg.n_hunters)]

            for i in range(env.cfg.n_hunters):
                agents[i].update(states[i], actions[i], rewards[i], next_states[i], done)

            total_reward_team += float(np.sum(rewards))
            obs = next_obs

        # episode end
        ep_rewards.append(total_reward_team)
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])

        # decay epsilon once per episode
        for ag in agents:
            ag.decay_epsilon()

        # lightweight progress print (optional)
        if (ep + 1) % 500 == 0:
            sr = successes / (ep + 1)
            avg_steps = (sum(steps_success) / len(steps_success)) if steps_success else float("inf")
            avg_r = sum(ep_rewards) / len(ep_rewards)
            print(f"[train] ep={ep+1} success_rate={sr:.3f} avg_steps_success={avg_steps:.2f} avg_reward={avg_r:.2f} eps={agents[0].cfg.epsilon:.3f}")

    return agents


def evaluate_greedy(env: Environment, agents: List[QAgent], episodes: int = 300) -> TrainStats:
    """This function evaluates the learned Q-learning agents using a purely greedy policy (ε = 0) and reports performance metrics."""
    successes = 0
    steps_success = []
    rewards = []

    for _ in range(episodes):
        obs = env.reset()
        done = False
        total_reward_team = 0.0

        while not done:
            states = [state_from_obs(obs, i) for i in range(env.cfg.n_hunters)]
            actions = [agents[i].act(states[i], training=False) for i in range(env.cfg.n_hunters)]
            obs, r, done, info = env.step(actions)
            total_reward_team += float(np.sum(r))

        rewards.append(total_reward_team)
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])

    return TrainStats(
        episodes=episodes,
        success_rate=successes / episodes,
        avg_steps_success=(sum(steps_success) / len(steps_success)) if steps_success else float("inf"),
        avg_reward=sum(rewards) / len(rewards),
    )
