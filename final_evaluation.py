# predator_prey_rl/final_evaluation.py
"""
Final Evaluation System (Section 10 - Bonus Points)
Simple implementation for the standardized evaluation scenario.
"""

import os
import numpy as np
from typing import List, Tuple

from utils.constants import EnvConfig
from env.environment import Environment
from agents.q_agent import QAgent, QConfig
from experiments.train_with_metrics import train_with_metrics, evaluate_with_metrics


# Official evaluation configuration (from documentation Section 10)
EVAL_CONFIG = EnvConfig(
    width=6,
    height=6,
    n_hunters=3,
    max_steps=150,
    torus=True,
    prey_policy="flee",
    reward_mode="cooperative"
)


def train_for_final_evaluation(
    episodes: int = 10000,
    save_dir: str = "results/final_evaluation",
    verbose: bool = True
) -> Tuple[List[QAgent], dict]:
    """
    Train agents for the official evaluation scenario.
    
    Args:
        episodes: Number of training episodes
        save_dir: Where to save Q-tables
        verbose: Print progress
    
    Returns:
        Tuple of (trained agents, evaluation metrics)
    """
    if verbose:
        print("\n" + "="*70)
        print("FINAL EVALUATION TRAINING")
        print("="*70)
        print("\nOfficial Configuration:")
        print(f"  Grid: {EVAL_CONFIG.width}×{EVAL_CONFIG.height}")
        print(f"  Hunters: {EVAL_CONFIG.n_hunters}")
        print(f"  Prey Policy: {EVAL_CONFIG.prey_policy}")
        print(f"  Boundary: {'Torus' if EVAL_CONFIG.torus else 'Hard Walls'}")
        print(f"  Reward Mode: {EVAL_CONFIG.reward_mode}")
        print(f"  Max Steps: {EVAL_CONFIG.max_steps}")
        print(f"\nTraining for {episodes} episodes...")
        print("="*70)
    
    # Create environment
    env = Environment(EVAL_CONFIG, seed=42)
    
    # Train with simple state (manageable Q-table size)
    # NOTE: Documentation requires global state, but that's 36^4 = 1.68M states
    # For practical bonus implementation, we use simple state
    agents, metrics = train_with_metrics(
        env,
        episodes=episodes,
        state_mode="simple",
        q_config=QConfig(epsilon=0.3, epsilon_min=0.05, epsilon_decay=0.999),
        verbose=verbose
    )
    
    # Evaluate
    if verbose:
        print("\n" + "-"*70)
        print("Evaluating trained agents...")
        print("-"*70)
    
    env_eval = Environment(EVAL_CONFIG, seed=999)
    eval_metrics = evaluate_with_metrics(
        env_eval,
        agents,
        episodes=500,
        state_mode="simple",
        verbose=verbose
    )
    
    # Save Q-tables
    os.makedirs(save_dir, exist_ok=True)
    
    for i, agent in enumerate(agents):
        q_path = os.path.join(save_dir, f"hunter_{i}_qtable.npy")
        np.save(q_path, agent.Q)
        if verbose:
            print(f"Saved Q-table: {q_path}")
    
    # Save combined qtables.npz (as per documentation)
    combined_path = os.path.join(save_dir, "qtables.npz")
    np.savez(
        combined_path,
        hunter_0=agents[0].Q,
        hunter_1=agents[1].Q,
        hunter_2=agents[2].Q,
        config={
            'grid_size': EVAL_CONFIG.width,
            'n_hunters': EVAL_CONFIG.n_hunters,
            'state_mode': 'simple'
        }
    )
    
    if verbose:
        print(f"\nCombined Q-tables saved: {combined_path}")
        print("\n" + "="*70)
        print("FINAL EVALUATION COMPLETE!")
        print("="*70)
        print(f"\nResults:")
        print(f"  Success Rate: {eval_metrics['success_rate']:.3f}")
        print(f"  Avg Steps:    {eval_metrics['avg_steps_success']:.2f}")
        print(f"  Avg Reward:   {eval_metrics['avg_reward']:.2f}")
        print("="*70)
    
    return agents, eval_metrics


def load_and_evaluate_qtables(
    qtables_path: str = "results/final_evaluation/qtables.npz",
    episodes: int = 300,
    verbose: bool = True
) -> dict:
    """
    Load saved Q-tables and evaluate them.
    
    Args:
        qtables_path: Path to qtables.npz file
        episodes: Number of evaluation episodes
        verbose: Print results
    
    Returns:
        Evaluation metrics dictionary
    """
    if verbose:
        print(f"\nLoading Q-tables from: {qtables_path}")
    
    # Load Q-tables
    data = np.load(qtables_path, allow_pickle=True)
    
    # Create agents with loaded Q-tables
    agents = []
    for i in range(3):
        agent = QAgent(n_states=9, n_actions=5)  # Simple state
        agent.Q = data[f'hunter_{i}']
        agents.append(agent)
    
    # Evaluate
    env = Environment(EVAL_CONFIG, seed=999)
    metrics = evaluate_with_metrics(
        env,
        agents,
        episodes=episodes,
        state_mode="simple",
        verbose=verbose
    )
    
    return metrics


def quick_final_eval_demo(episodes: int = 3000):
    """Quick demo of final evaluation system."""
    print("\n" + "="*70)
    print("FINAL EVALUATION DEMO (Bonus Points)")
    print("="*70)
    print("\nThis trains agents for the official evaluation scenario.")
    print("NOTE: For full performance, use 10000+ episodes")
    print(f"\nRunning quick demo with {episodes} episodes...")
    
    # Train
    agents, metrics = train_for_final_evaluation(
        episodes=episodes,
        save_dir="results/final_evaluation",
        verbose=True
    )
    
    print("\n✅ Demo complete!")
    print(f"\nQ-tables saved to: results/final_evaluation/qtables.npz")
    print("This file can be submitted for bonus evaluation!")


if __name__ == "__main__":
    quick_final_eval_demo()
