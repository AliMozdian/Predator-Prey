# predator_prey_rl/visualization/plots.py
"""
Visualization functions for experiment results.
Creates publication-ready plots for analysis and reports.
"""

from __future__ import annotations
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

# Set style for publication-quality plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9


def plot_training_curves(
    curves: Dict[str, List[float]],
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot training curves (success rate, avg steps, avg reward).
    
    Args:
        curves: Dictionary with 'episodes', 'success_rate', 'avg_steps', 'avg_reward'
        title: Plot title
        save_path: Path to save figure (optional)
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    episodes = curves['episodes']
    
    # Success Rate
    axes[0].plot(episodes, curves['success_rate'], linewidth=2, color='#2ecc71')
    axes[0].set_ylabel('Success Rate')
    axes[0].set_title(f'{title} - Success Rate')
    axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3)
    
    # Average Steps
    axes[1].plot(episodes, curves['avg_steps'], linewidth=2, color='#3498db')
    axes[1].set_ylabel('Average Steps to Capture')
    axes[1].set_title(f'{title} - Efficiency')
    axes[1].grid(True, alpha=0.3)
    
    # Average Reward
    axes[2].plot(episodes, curves['avg_reward'], linewidth=2, color='#e74c3c')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Average Reward')
    axes[2].set_title(f'{title} - Reward')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison_bars(
    comparison: Dict[str, Dict[str, Any]],
    metric: str = 'success_rate',
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Create bar chart comparing scenarios.
    
    Args:
        comparison: Dictionary from compare_scenarios()
        metric: 'success_rate', 'avg_steps_success', or 'avg_reward'
        title: Plot title (auto-generated if None)
        save_path: Path to save figure
        show: Whether to display
    """
    scenario_names = list(comparison.keys())
    means = [comparison[s][metric]['mean'] for s in scenario_names]
    stds = [comparison[s][metric]['std'] for s in scenario_names]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create bars
    x = np.arange(len(scenario_names))
    bars = ax.bar(x, means, yerr=stds, capsize=5, 
                   color='#3498db', alpha=0.7, edgecolor='black')
    
    # Labels
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('_', ' ').title() for s in scenario_names], 
                        rotation=45, ha='right')
    
    metric_labels = {
        'success_rate': 'Success Rate',
        'avg_steps_success': 'Average Steps to Capture',
        'avg_reward': 'Average Reward'
    }
    ax.set_ylabel(metric_labels.get(metric, metric))
    
    if title is None:
        title = f'Comparison: {metric_labels.get(metric, metric)}'
    ax.set_title(title)
    
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_multi_scenario_comparison(
    scenarios: List[Tuple[str, Dict[str, List[float]]]],
    metric: str = 'success_rate',
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot multiple scenarios on the same axes for comparison.
    
    Args:
        scenarios: List of (name, curves_dict) tuples
        metric: Which metric to plot
        title: Plot title
        save_path: Path to save
        show: Whether to display
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', 
              '#1abc9c', '#34495e', '#e67e22']
    
    for i, (name, curves) in enumerate(scenarios):
        color = colors[i % len(colors)]
        ax.plot(curves['episodes'], curves[metric], 
                label=name, linewidth=2, color=color, alpha=0.8)
    
    ax.set_xlabel('Episode')
    
    metric_labels = {
        'success_rate': 'Success Rate',
        'avg_steps': 'Average Steps to Capture',
        'avg_reward': 'Average Reward'
    }
    ax.set_ylabel(metric_labels.get(metric, metric))
    
    if title is None:
        title = f'Training Progress: {metric_labels.get(metric, metric)}'
    ax.set_title(title)
    
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_grid_heatmap(
    position_data: np.ndarray,
    grid_size: Tuple[int, int],
    title: str = "Agent Position Heatmap",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot heatmap of agent positions on the grid.
    
    Args:
        position_data: 2D array of position frequencies
        grid_size: (width, height) of grid
        title: Plot title
        save_path: Path to save
        show: Whether to display
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Create heatmap
    sns.heatmap(position_data, annot=False, cmap='YlOrRd', 
                cbar_kws={'label': 'Visit Frequency'},
                ax=ax, square=True)
    
    ax.set_title(title)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_summary_figure(
    comparison: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Create a comprehensive summary figure with multiple subplots.
    
    Args:
        comparison: Dictionary from compare_scenarios()
        save_path: Path to save
        show: Whether to display
    """
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    scenario_names = list(comparison.keys())
    
    # Success Rate
    ax1 = fig.add_subplot(gs[0, 0])
    means = [comparison[s]['success_rate']['mean'] for s in scenario_names]
    stds = [comparison[s]['success_rate']['std'] for s in scenario_names]
    x = np.arange(len(scenario_names))
    ax1.bar(x, means, yerr=stds, capsize=5, color='#2ecc71', alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.split('\\')[-1] for s in scenario_names], rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel('Success Rate')
    ax1.set_title('Success Rate by Scenario')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Average Steps
    ax2 = fig.add_subplot(gs[0, 1])
    if all('avg_steps_success' in comparison[s] for s in scenario_names):
        means = [comparison[s]['avg_steps_success']['mean'] for s in scenario_names]
        stds = [comparison[s]['avg_steps_success']['std'] for s in scenario_names]
        ax2.bar(x, means, yerr=stds, capsize=5, color='#3498db', alpha=0.7)
        ax2.set_xticks(x)
        ax2.set_xticklabels([s.split('\\')[-1] for s in scenario_names], rotation=45, ha='right', fontsize=8)
        ax2.set_ylabel('Average Steps')
        ax2.set_title('Efficiency (Steps to Capture)')
        ax2.grid(True, alpha=0.3, axis='y')
    
    # Average Reward
    ax3 = fig.add_subplot(gs[1, 0])
    means = [comparison[s]['avg_reward']['mean'] for s in scenario_names]
    stds = [comparison[s]['avg_reward']['std'] for s in scenario_names]
    ax3.bar(x, means, yerr=stds, capsize=5, color='#e74c3c', alpha=0.7)
    ax3.set_xticks(x)
    ax3.set_xticklabels([s.split('\\')[-1] for s in scenario_names], rotation=45, ha='right', fontsize=8)
    ax3.set_ylabel('Average Reward')
    ax3.set_title('Average Reward by Scenario')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Summary Text
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    summary_text = "Experiment Summary\n" + "="*40 + "\n\n"
    summary_text += f"Total Scenarios: {len(scenario_names)}\n"
    summary_text += f"Runs per Scenario: {comparison[scenario_names[0]]['n_runs']}\n\n"
    
    # Best performers
    best_success = max(scenario_names, key=lambda s: comparison[s]['success_rate']['mean'])
    summary_text += f"Best Success Rate:\n  {best_success.split(chr(92))[-1]}\n"
    summary_text += f"  {comparison[best_success]['success_rate']['mean']:.3f}\n\n"
    
    if all('avg_steps_success' in comparison[s] for s in scenario_names):
        best_steps = min(scenario_names, key=lambda s: comparison[s]['avg_steps_success']['mean'])
        summary_text += f"Most Efficient (Fewest Steps):\n  {best_steps.split(chr(92))[-1]}\n"
        summary_text += f"  {comparison[best_steps]['avg_steps_success']['mean']:.2f} steps\n\n"
    
    best_reward = max(scenario_names, key=lambda s: comparison[s]['avg_reward']['mean'])
    summary_text += f"Best Reward:\n  {best_reward.split(chr(92))[-1]}\n"
    summary_text += f"  {comparison[best_reward]['avg_reward']['mean']:.2f}\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    fig.suptitle('Comprehensive Experiment Analysis', fontsize=16, fontweight='bold')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
