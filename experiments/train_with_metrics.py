# predator_prey_rl/experiments/train_with_metrics.py
"""
Enhanced training with comprehensive metrics tracking.
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
from datetime import datetime

from env.environment import Environment
from agents.q_agent import QAgent, QConfig
from utils.state import state_from_obs, get_state_space_size
from experiments.metrics import MetricsTracker, TrainingMetrics, ExperimentResult


def train_with_metrics(
    env: Environment,
    episodes: int = 5000,
    seed_offset: int = 0,
    state_mode: str = "simple",
    q_config: QConfig | None = None,
    verbose: bool = True,
    progress_interval: int = 500
) -> Tuple[List[QAgent], TrainingMetrics]:
    """
    Train Q-learning agents with detailed metrics tracking.
    
    Returns:
        Tuple of (trained agents, training metrics)
    """
    # Calculate state space size
    n_states = get_state_space_size(
        mode=state_mode,
        grid_width=env.cfg.width,
        grid_height=env.cfg.height,
        n_hunters=env.cfg.n_hunters
    )
    
    if verbose:
        print(f"Training: state_mode='{state_mode}', n_states={n_states}, episodes={episodes}")
    
    # Create agents
    cfg = q_config or QConfig()
    agents = [
        QAgent(n_states=n_states, cfg=cfg, seed=100 + i + seed_offset)
        for i in range(env.cfg.n_hunters)
    ]
    
    # Create metrics tracker
    tracker = MetricsTracker()
    
    # Training loop
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward_team = 0.0
        
        while not done:
            # Get states and actions
            states = [
                state_from_obs(obs, i, mode=state_mode,
                             grid_width=env.cfg.width,
                             grid_height=env.cfg.height)
                for i in range(env.cfg.n_hunters)
            ]
            actions = [agents[i].act(states[i], training=True) for i in range(env.cfg.n_hunters)]
            
            # Step environment
            next_obs, rewards, done, info = env.step(actions)
            next_states = [
                state_from_obs(next_obs, i, mode=state_mode,
                             grid_width=env.cfg.width,
                             grid_height=env.cfg.height)
                for i in range(env.cfg.n_hunters)
            ]
            
            # Update agents
            for i in range(env.cfg.n_hunters):
                agents[i].update(states[i], actions[i], rewards[i], next_states[i], done)
            
            total_reward_team += float(np.sum(rewards))
            obs = next_obs
        
        # Record episode metrics
        tracker.record_episode(
            episode=ep,
            success=info.get("capture", False),
            steps=obs["step"],
            total_reward=total_reward_team,
            captured_by=info.get("captured_by")
        )
        
        # Decay epsilon
        for ag in agents:
            ag.decay_epsilon()
        
        # Print progress
        if verbose and (ep + 1) % progress_interval == 0:
            tracker.print_progress(window=100)
    
    return agents, tracker.get_metrics()


def evaluate_with_metrics(
    env: Environment,
    agents: List[QAgent],
    episodes: int = 300,
    state_mode: str = "simple",
    verbose: bool = True
) -> Dict[str, float]:
    """
    Evaluate agents and return detailed metrics.
    
    Returns:
        Dictionary with evaluation metrics
    """
    tracker = MetricsTracker()
    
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
            obs, rewards, done, info = env.step(actions)
            total_reward_team += float(np.sum(rewards))
        
        tracker.record_episode(
            episode=ep,
            success=info.get("capture", False),
            steps=obs["step"],
            total_reward=total_reward_team,
            captured_by=info.get("captured_by")
        )
    
    # Calculate metrics
    metrics_obj = tracker.get_metrics()
    success_count = sum(metrics_obj.successes)
    success_steps = [s for s, success in zip(metrics_obj.steps, metrics_obj.successes) if success]
    
    metrics = {
        'episodes': episodes,
        'success_rate': success_count / episodes,
        'avg_steps_success': np.mean(success_steps) if success_steps else float('inf'),
        'avg_reward': np.mean(metrics_obj.rewards),
        'success_count': success_count,
    }
    
    if verbose:
        print(f"[Eval] Success: {metrics['success_rate']:.3f} | "
              f"Avg Steps: {metrics['avg_steps_success']:.2f} | "
              f"Avg Reward: {metrics['avg_reward']:.2f}")
    
    return metrics


def run_complete_experiment(
    env_config,
    train_episodes: int = 5000,
    eval_episodes: int = 300,
    state_mode: str = "simple",
    q_config: QConfig | None = None,
    seed: int = 42,
    save_path: str | None = None,
    verbose: bool = True
) -> ExperimentResult:
    """
    Run a complete experiment: train + evaluate + save.
    
    Args:
        env_config: Environment configuration
        train_episodes: Number of training episodes
        eval_episodes: Number of evaluation episodes
        state_mode: State representation mode
        q_config: Q-learning configuration
        seed: Random seed
        save_path: Path to save results (optional)
        verbose: Print progress
    
    Returns:
        ExperimentResult object
    """
    from env.environment import Environment
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Running Experiment")
        print(f"{'='*70}")
        print(f"Config: {vars(env_config)}")
        print(f"State Mode: {state_mode}")
        print(f"Seed: {seed}")
    
    # Training
    env_train = Environment(env_config, seed=seed)
    agents, training_metrics = train_with_metrics(
        env_train,
        episodes=train_episodes,
        seed_offset=0,
        state_mode=state_mode,
        q_config=q_config,
        verbose=verbose
    )
    
    # Evaluation
    env_eval = Environment(env_config, seed=seed + 1000)
    eval_metrics = evaluate_with_metrics(
        env_eval,
        agents,
        episodes=eval_episodes,
        state_mode=state_mode,
        verbose=verbose
    )
    
    # Create result
    result = ExperimentResult(
        config=vars(env_config),
        training_metrics=training_metrics,
        eval_metrics=eval_metrics,
        timestamp=datetime.now().isoformat(),
        seed=seed
    )
    
    # Save if requested
    if save_path:
        result.save(save_path)
        if verbose:
            print(f"Results saved to: {save_path}")
    
    return result
