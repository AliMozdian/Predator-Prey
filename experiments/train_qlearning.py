# Training loop & metrics
# predator_prey_rl/experiments/train_qlearning.py

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np

from env.environment import Environment
from agents.q_agent import QAgent, QConfig
from utils.state import state_from_obs, get_state_space_size


@dataclass
class TrainStats:
    episodes: int
    success_rate: float
    avg_steps_success: float
    avg_reward: float


def train_qlearning(
    env: Environment, 
    episodes: int = 5000, 
    seed_offset: int = 0,
    state_mode: str = "simple",
    q_config: QConfig | None = None,
    verbose: bool = True
) -> List[QAgent]:
    """
    Train Q-learning agents with configurable state representation.
    
    Args:
        env: Environment instance
        episodes: Number of training episodes
        seed_offset: Offset for agent random seeds
        state_mode: State representation mode ("simple", "enhanced", or "global")
        q_config: Q-learning hyperparameters (uses defaults if None)
        verbose: Print progress during training
    
    Returns:
        List of trained QAgent objects
    """
    # Calculate state space size based on mode
    n_states = get_state_space_size(
        mode=state_mode,
        grid_width=env.cfg.width,
        grid_height=env.cfg.height,
        n_hunters=env.cfg.n_hunters
    )
    
    if verbose:
        print(f"Training with state_mode='{state_mode}', n_states={n_states}")
    
    # Create Q-agents
    cfg = q_config or QConfig()
    agents = [
        QAgent(n_states=n_states, cfg=cfg, seed=100 + i + seed_offset) 
        for i in range(env.cfg.n_hunters)
    ]

    successes = 0
    steps_success = []
    ep_rewards = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward_team = 0.0

        while not done:
            states = [
                state_from_obs(obs, i, mode=state_mode, 
                             grid_width=env.cfg.width, 
                             grid_height=env.cfg.height) 
                for i in range(env.cfg.n_hunters)
            ]
            actions = [agents[i].act(states[i], training=True) for i in range(env.cfg.n_hunters)]

            next_obs, rewards, done, info = env.step(actions)
            next_states = [
                state_from_obs(next_obs, i, mode=state_mode,
                             grid_width=env.cfg.width,
                             grid_height=env.cfg.height)
                for i in range(env.cfg.n_hunters)
            ]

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

        # lightweight progress print
        if verbose and (ep + 1) % 500 == 0:
            sr = successes / (ep + 1)
            avg_steps = (sum(steps_success) / len(steps_success)) if steps_success else float("inf")
            avg_r = sum(ep_rewards) / len(ep_rewards)
            print(f"[train] ep={ep+1}/{episodes} | success_rate={sr:.3f} | "
                  f"avg_steps={avg_steps:.2f} | avg_reward={avg_r:.2f} | eps={agents[0].cfg.epsilon:.3f}")

    return agents


def evaluate_greedy(
    env: Environment, 
    agents: List[QAgent], 
    episodes: int = 300,
    state_mode: str = "simple",
    verbose: bool = True
) -> TrainStats:
    """
    Evaluate Q-learning agents using greedy policy (ε = 0).
    
    Args:
        env: Environment instance
        agents: List of trained QAgent objects
        episodes: Number of evaluation episodes
        state_mode: State representation mode (must match training)
        verbose: Print progress
    
    Returns:
        TrainStats with evaluation metrics
    """
    successes = 0
    steps_success = []
    rewards = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward_team = 0.0

        while not done:
            states = [
                state_from_obs(obs, i, mode=state_mode,
                             grid_width=env.cfg.width,
                             grid_height=env.cfg.height)
                for i in range(env.cfg.n_hunters)
            ]
            actions = [agents[i].act(states[i], training=False) for i in range(env.cfg.n_hunters)]
            obs, r, done, info = env.step(actions)
            total_reward_team += float(np.sum(r))

        rewards.append(total_reward_team)
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])

    stats = TrainStats(
        episodes=episodes,
        success_rate=successes / episodes,
        avg_steps_success=(sum(steps_success) / len(steps_success)) if steps_success else float("inf"),
        avg_reward=sum(rewards) / len(rewards),
    )
    
    if verbose:
        print(f"\n[eval] episodes={stats.episodes} | success_rate={stats.success_rate:.3f} | "
              f"avg_steps={stats.avg_steps_success:.2f} | avg_reward={stats.avg_reward:.2f}")
    
    return stats


def train_multiple_runs(
    env_config,
    episodes: int = 5000,
    n_runs: int = 3,
    state_mode: str = "simple",
    q_config: QConfig | None = None
) -> Tuple[List[List[QAgent]], List[TrainStats]]:
    """
    Train multiple runs with different seeds for statistical analysis.
    
    Returns:
        Tuple of (list of agent lists, list of stats)
    """
    from env.environment import Environment
    
    all_agents = []
    all_stats = []
    
    for run in range(n_runs):
        print(f"\n{'='*60}")
        print(f"Run {run+1}/{n_runs}")
        print(f"{'='*60}")
        
        # Create fresh environment with different seed
        env_train = Environment(env_config, seed=42 + run * 100)
        env_eval = Environment(env_config, seed=999 + run * 100)
        
        # Train
        agents = train_qlearning(
            env_train, 
            episodes=episodes, 
            seed_offset=run * 10,
            state_mode=state_mode,
            q_config=q_config
        )
        
        # Evaluate
        stats = evaluate_greedy(env_eval, agents, episodes=300, state_mode=state_mode)
        
        all_agents.append(agents)
        all_stats.append(stats)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary of {n_runs} runs:")
    print(f"{'='*60}")
    success_rates = [s.success_rate for s in all_stats]
    avg_steps = [s.avg_steps_success for s in all_stats if s.avg_steps_success != float('inf')]
    
    print(f"Success Rate: {np.mean(success_rates):.3f} ± {np.std(success_rates):.3f}")
    if avg_steps:
        print(f"Avg Steps (when successful): {np.mean(avg_steps):.2f} ± {np.std(avg_steps):.2f}")
    
    return all_agents, all_stats