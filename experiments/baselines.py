# predator_prey_rl/experiments/baselines.py
"""
Baseline agent comparison and evaluation.
Compare Q-learning against random and greedy baselines.
"""

from __future__ import annotations
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np

from env.environment import Environment
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from agents.q_agent import QAgent
from utils.state import state_from_obs


@dataclass
class BaselineResult:
    """Results from baseline evaluation."""
    name: str
    episodes: int
    success_rate: float
    avg_steps_success: float
    avg_reward: float
    
    def print(self):
        print(f"{self.name:>15} | Success: {self.success_rate:.3f} | "
              f"Steps: {self.avg_steps_success:6.2f} | "
              f"Reward: {self.avg_reward:5.2f}")


def evaluate_random_baseline(
    env: Environment,
    episodes: int = 300,
    seed: int = 42
) -> BaselineResult:
    """Evaluate random agents."""
    agents = [RandomAgent(seed=seed + i) for i in range(env.cfg.n_hunters)]
    
    successes = 0
    steps_success = []
    rewards = []
    
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        
        while not done:
            actions = [agent.act(obs, i) for i, agent in enumerate(agents)]
            obs, r, done, info = env.step(actions)
            total_reward += np.sum(r)
        
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])
        rewards.append(total_reward)
    
    return BaselineResult(
        name="Random",
        episodes=episodes,
        success_rate=successes / episodes,
        avg_steps_success=np.mean(steps_success) if steps_success else float('inf'),
        avg_reward=np.mean(rewards)
    )


def evaluate_greedy_baseline(
    env: Environment,
    episodes: int = 300
) -> BaselineResult:
    """Evaluate greedy agents."""
    agents = [GreedyAgent() for _ in range(env.cfg.n_hunters)]
    
    successes = 0
    steps_success = []
    rewards = []
    
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        
        while not done:
            actions = [agent.act(obs, i) for i, agent in enumerate(agents)]
            obs, r, done, info = env.step(actions)
            total_reward += np.sum(r)
        
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])
        rewards.append(total_reward)
    
    return BaselineResult(
        name="Greedy",
        episodes=episodes,
        success_rate=successes / episodes,
        avg_steps_success=np.mean(steps_success) if steps_success else float('inf'),
        avg_reward=np.mean(rewards)
    )


def evaluate_qlearning_baseline(
    env: Environment,
    agents: List[QAgent],
    episodes: int = 300,
    state_mode: str = "simple"
) -> BaselineResult:
    """Evaluate Q-learning agents."""
    successes = 0
    steps_success = []
    rewards = []
    
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        
        while not done:
            states = [
                state_from_obs(obs, i, mode=state_mode,
                             grid_width=env.cfg.width,
                             grid_height=env.cfg.height)
                for i in range(env.cfg.n_hunters)
            ]
            actions = [agents[i].act(states[i], training=False) for i in range(env.cfg.n_hunters)]
            obs, r, done, info = env.step(actions)
            total_reward += np.sum(r)
        
        if info.get("capture"):
            successes += 1
            steps_success.append(obs["step"])
        rewards.append(total_reward)
    
    return BaselineResult(
        name="Q-Learning",
        episodes=episodes,
        success_rate=successes / episodes,
        avg_steps_success=np.mean(steps_success) if steps_success else float('inf'),
        avg_reward=np.mean(rewards)
    )


def compare_all_baselines(
    env: Environment,
    qlearning_agents: List[QAgent],
    episodes: int = 300,
    state_mode: str = "simple",
    verbose: bool = True
) -> Dict[str, BaselineResult]:
    """
    Compare all baselines: Random, Greedy, Q-Learning.
    """
    if verbose:
        print("\n" + "="*70)
        print("Baseline Comparison")
        print("="*70)
    
    results = {}
    
    # Random
    if verbose:
        print("Evaluating Random agents...")
    results['random'] = evaluate_random_baseline(env, episodes)
    
    # Greedy
    if verbose:
        print("Evaluating Greedy agents...")
    results['greedy'] = evaluate_greedy_baseline(env, episodes)
    
    # Q-Learning
    if verbose:
        print("Evaluating Q-Learning agents...")
    results['qlearning'] = evaluate_qlearning_baseline(env, qlearning_agents, episodes, state_mode)
    
    # Print comparison
    if verbose:
        print("\n" + "-"*70)
        print(f"{'Agent':>15} | {'Success':^10} | {'Avg Steps':^10} | {'Avg Reward':^10}")
        print("-"*70)
        for name, result in results.items():
            result.print()
        print("-"*70)
    
    return results


def calculate_improvement(
    qlearning_result: BaselineResult,
    baseline_result: BaselineResult
) -> Dict[str, float]:
    """Calculate improvement of Q-learning over baseline."""
    improvements = {}
    
    # Success rate improvement
    if baseline_result.success_rate > 0:
        improvements['success_rate_improvement'] = (
            (qlearning_result.success_rate - baseline_result.success_rate) / 
            baseline_result.success_rate * 100
        )
    
    # Steps improvement (lower is better, so flip the sign)
    if baseline_result.avg_steps_success != float('inf'):
        improvements['steps_improvement'] = (
            (baseline_result.avg_steps_success - qlearning_result.avg_steps_success) /
            baseline_result.avg_steps_success * 100
        )
    
    # Reward improvement
    if baseline_result.avg_reward != 0:
        improvements['reward_improvement'] = (
            (qlearning_result.avg_reward - baseline_result.avg_reward) /
            abs(baseline_result.avg_reward) * 100
        )
    
    return improvements


def print_improvement_report(results: Dict[str, BaselineResult]):
    """Print detailed improvement report."""
    if 'qlearning' not in results:
        print("No Q-learning results to compare!")
        return
    
    qlearning = results['qlearning']
    
    print("\n" + "="*70)
    print("Q-Learning Improvement Over Baselines")
    print("="*70)
    
    for name, baseline in results.items():
        if name == 'qlearning':
            continue
        
        improvements = calculate_improvement(qlearning, baseline)
        
        print(f"\nVs {baseline.name}:")
        if 'success_rate_improvement' in improvements:
            print(f"  Success Rate: {improvements['success_rate_improvement']:+.1f}%")
        if 'steps_improvement' in improvements:
            print(f"  Steps Reduction: {improvements['steps_improvement']:+.1f}%")
        if 'reward_improvement' in improvements:
            print(f"  Reward Increase: {improvements['reward_improvement']:+.1f}%")
    
    print("="*70)
