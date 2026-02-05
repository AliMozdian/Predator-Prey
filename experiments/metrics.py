# predator_prey_rl/experiments/metrics.py
"""
Metrics collection and tracking system for experiments.
Tracks training progress, saves results, and provides analysis tools.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import json
import os
from datetime import datetime
import numpy as np


@dataclass
class EpisodeMetrics:
    """Metrics for a single episode."""
    episode: int
    success: bool
    steps: int
    total_reward: float
    captured_by: Optional[int] = None


@dataclass
class TrainingMetrics:
    """Aggregated metrics over training."""
    episode_metrics: List[EpisodeMetrics]
    
    def __post_init__(self):
        self.episodes = [m.episode for m in self.episode_metrics]
        self.successes = [m.success for m in self.episode_metrics]
        self.steps = [m.steps for m in self.episode_metrics]
        self.rewards = [m.total_reward for m in self.episode_metrics]
    
    def get_success_rate(self, window: int = 100) -> List[float]:
        """Calculate rolling success rate."""
        rates = []
        for i in range(len(self.successes)):
            start = max(0, i - window + 1)
            window_successes = self.successes[start:i+1]
            rates.append(sum(window_successes) / len(window_successes))
        return rates
    
    def get_avg_steps(self, window: int = 100, only_success: bool = True) -> List[float]:
        """Calculate rolling average steps."""
        avgs = []
        for i in range(len(self.steps)):
            start = max(0, i - window + 1)
            if only_success:
                window_steps = [s for s, success in zip(self.steps[start:i+1], self.successes[start:i+1]) if success]
            else:
                window_steps = self.steps[start:i+1]
            
            if window_steps:
                avgs.append(sum(window_steps) / len(window_steps))
            else:
                avgs.append(0)
        return avgs
    
    def get_avg_reward(self, window: int = 100) -> List[float]:
        """Calculate rolling average reward."""
        avgs = []
        for i in range(len(self.rewards)):
            start = max(0, i - window + 1)
            window_rewards = self.rewards[start:i+1]
            avgs.append(sum(window_rewards) / len(window_rewards))
        return avgs
    
    def save(self, filepath: str):
        """Save metrics to JSON file."""
        data = {
            'episode_metrics': [asdict(m) for m in self.episode_metrics],
            'summary': {
                'total_episodes': len(self.episode_metrics),
                'final_success_rate': sum(self.successes[-100:]) / min(100, len(self.successes)),
                'final_avg_steps': np.mean([s for s, success in zip(self.steps[-100:], self.successes[-100:]) if success]),
                'final_avg_reward': np.mean(self.rewards[-100:]),
            }
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @staticmethod
    def load(filepath: str) -> 'TrainingMetrics':
        """Load metrics from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        episode_metrics = [EpisodeMetrics(**m) for m in data['episode_metrics']]
        return TrainingMetrics(episode_metrics=episode_metrics)


@dataclass
class ExperimentResult:
    """Complete result of an experiment run."""
    config: Dict[str, Any]
    training_metrics: TrainingMetrics
    eval_metrics: Dict[str, float]
    timestamp: str
    seed: int
    
    def save(self, filepath: str):
        """Save complete experiment result."""
        data = {
            'config': self.config,
            'eval_metrics': self.eval_metrics,
            'timestamp': self.timestamp,
            'seed': self.seed,
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save config and eval metrics
        config_path = filepath.replace('.json', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        # Save training metrics separately
        metrics_path = filepath.replace('.json', '_metrics.json')
        self.training_metrics.save(metrics_path)
    
    @staticmethod
    def load(filepath: str) -> 'ExperimentResult':
        """Load complete experiment result."""
        config_path = filepath.replace('.json', '_config.json')
        metrics_path = filepath.replace('.json', '_metrics.json')
        
        with open(config_path, 'r') as f:
            data = json.load(f)
        
        training_metrics = TrainingMetrics.load(metrics_path)
        
        return ExperimentResult(
            config=data['config'],
            training_metrics=training_metrics,
            eval_metrics=data['eval_metrics'],
            timestamp=data['timestamp'],
            seed=data['seed']
        )


class MetricsTracker:
    """Real-time metrics tracking during training."""
    
    def __init__(self):
        self.episode_metrics: List[EpisodeMetrics] = []
    
    def record_episode(self, episode: int, success: bool, steps: int, 
                      total_reward: float, captured_by: Optional[int] = None):
        """Record metrics for one episode."""
        self.episode_metrics.append(
            EpisodeMetrics(
                episode=episode,
                success=success,
                steps=steps,
                total_reward=total_reward,
                captured_by=captured_by
            )
        )
    
    def get_metrics(self) -> TrainingMetrics:
        """Get TrainingMetrics object."""
        return TrainingMetrics(episode_metrics=self.episode_metrics)
    
    def print_progress(self, window: int = 100):
        """Print current training progress."""
        if not self.episode_metrics:
            return
        
        metrics = self.get_metrics()
        recent_success = sum(metrics.successes[-window:]) / min(window, len(metrics.successes))
        recent_steps = [s for s, success in zip(metrics.steps[-window:], metrics.successes[-window:]) if success]
        avg_steps = np.mean(recent_steps) if recent_steps else 0
        avg_reward = np.mean(metrics.rewards[-window:])
        
        print(f"Episode {len(self.episode_metrics):5d} | "
              f"Success: {recent_success:.3f} | "
              f"Avg Steps: {avg_steps:.2f} | "
              f"Avg Reward: {avg_reward:.2f}")


class MultiRunStats:
    """Statistics across multiple runs."""
    
    def __init__(self, results: List[ExperimentResult]):
        self.results = results
    
    def get_summary(self) -> Dict[str, Any]:
        """Get statistical summary across runs."""
        success_rates = [r.eval_metrics['success_rate'] for r in self.results]
        avg_steps = [r.eval_metrics['avg_steps_success'] for r in self.results if r.eval_metrics['avg_steps_success'] != float('inf')]
        avg_rewards = [r.eval_metrics['avg_reward'] for r in self.results]
        
        summary = {
            'n_runs': len(self.results),
            'success_rate': {
                'mean': np.mean(success_rates),
                'std': np.std(success_rates),
                'min': np.min(success_rates),
                'max': np.max(success_rates),
            },
            'avg_reward': {
                'mean': np.mean(avg_rewards),
                'std': np.std(avg_rewards),
                'min': np.min(avg_rewards),
                'max': np.max(avg_rewards),
            }
        }
        
        if avg_steps:
            summary['avg_steps_success'] = {
                'mean': np.mean(avg_steps),
                'std': np.std(avg_steps),
                'min': np.min(avg_steps),
                'max': np.max(avg_steps),
            }
        
        return summary
    
    def print_summary(self):
        """Print formatted summary."""
        summary = self.get_summary()
        print(f"\n{'='*70}")
        print(f"Multi-Run Summary ({summary['n_runs']} runs)")
        print(f"{'='*70}")
        print(f"Success Rate: {summary['success_rate']['mean']:.3f} ± {summary['success_rate']['std']:.3f}")
        if 'avg_steps_success' in summary:
            print(f"Avg Steps:    {summary['avg_steps_success']['mean']:.2f} ± {summary['avg_steps_success']['std']:.2f}")
        print(f"Avg Reward:   {summary['avg_reward']['mean']:.2f} ± {summary['avg_reward']['std']:.2f}")
        print(f"{'='*70}\n")
    
    def save(self, filepath: str):
        """Save multi-run statistics."""
        summary = self.get_summary()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
