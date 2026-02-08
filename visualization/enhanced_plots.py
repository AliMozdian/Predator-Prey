# predator_prey_rl/visualization/enhanced_plots.py
"""
Enhanced plotting functions with clear parameter annotations.
Shows fixed parameters on comparison plots for clarity.
"""

from __future__ import annotations
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 10


def plot_comparison_with_params(
    comparison: Dict[str, Dict[str, Any]],
    metric: str = 'success_rate',
    title: Optional[str] = None,
    fixed_params: Optional[Dict[str, Any]] = None,
    varying_param: str = "scenario",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Create bar chart with fixed parameters clearly annotated.
    
    Args:
        comparison: Dictionary from compare_scenarios()
        metric: Metric to plot
        title: Plot title
        fixed_params: Dict of fixed parameters to display
        varying_param: Name of the varying parameter
        save_path: Path to save
        show: Whether to display
    """
    scenario_names = list(comparison.keys())
    means = [comparison[s][metric]['mean'] for s in scenario_names]
    stds = [comparison[s][metric]['std'] for s in scenario_names]
    
    # Create figure with extra space for parameter box
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create bars
    x = np.arange(len(scenario_names))
    bars = ax.bar(x, means, yerr=stds, capsize=5, 
                   color='#3498db', alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Labels
    ax.set_xticks(x)
    labels = [s.split('\\')[-1].replace('_', ' ').title() for s in scenario_names]
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=11)
    
    metric_labels = {
        'success_rate': 'Success Rate',
        'avg_steps_success': 'Average Steps to Capture',
        'avg_reward': 'Average Reward'
    }
    ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12, fontweight='bold')
    
    if title is None:
        title = f'Comparison: {varying_param.replace("_", " ").title()}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add parameter box if provided
    if fixed_params:
        param_text = "Fixed Parameters:\n" + "─" * 30 + "\n"
        for key, value in fixed_params.items():
            param_text += f"{key.replace('_', ' ').title()}: {value}\n"
        
        # Add box in upper right
        props = dict(boxstyle='round,pad=0.8', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=2)
        ax.text(0.98, 0.98, param_text.strip(), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=props, family='monospace', fontweight='bold')
    
    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                f'{mean:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_learning_curves_with_params(
    scenarios: List[Tuple[str, Dict[str, List[float]]]],
    metric: str = 'success_rate',
    title: Optional[str] = None,
    fixed_params: Optional[Dict[str, Any]] = None,
    varying_param: str = "scenario",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot learning curves with parameter annotations.
    
    Args:
        scenarios: List of (name, curves_dict)
        metric: Which metric to plot
        title: Plot title
        fixed_params: Fixed parameters to display
        varying_param: What's being varied
        save_path: Path to save
        show: Whether to display
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', 
              '#1abc9c', '#34495e', '#e67e22']
    
    for i, (name, curves) in enumerate(scenarios):
        color = colors[i % len(colors)]
        ax.plot(curves['episodes'], curves[metric], 
                label=name, linewidth=2.5, color=color, alpha=0.9)
    
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    
    metric_labels = {
        'success_rate': 'Success Rate',
        'avg_steps': 'Average Steps to Capture',
        'avg_reward': 'Average Reward'
    }
    ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12, fontweight='bold')
    
    if title is None:
        title = f'Learning Progress: {varying_param.replace("_", " ").title()}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    ax.legend(loc='best', fontsize=11, framealpha=0.9, edgecolor='black', fancybox=True)
    ax.grid(True, alpha=0.3)
    
    # Add parameter box
    if fixed_params:
        param_text = "Fixed Parameters:\n" + "─" * 30 + "\n"
        for key, value in fixed_params.items():
            param_text += f"{key.replace('_', ' ').title()}: {value}\n"
        
        props = dict(boxstyle='round,pad=0.8', facecolor='lightblue', alpha=0.8, edgecolor='black', linewidth=2)
        ax.text(0.02, 0.98, param_text.strip(), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='left',
                bbox=props, family='monospace', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# Predefined parameter sets for common scenarios
SCENARIO_PARAMS = {
    '01_coop_vs_selfish': {
        'varying': 'Reward Mode',
        'fixed': {
            'Grid Size': '8×8',
            'Hunters': 2,
            'Prey Policy': 'Random',
            'Boundary': 'Hard Walls',
            'State Mode': 'Simple'
        }
    },
    '02_grid_sizes': {
        'varying': 'Grid Size',
        'fixed': {
            'Hunters': 2,
            'Prey Policy': 'Random',
            'Reward Mode': 'Cooperative',
            'Boundary': 'Hard Walls',
            'State Mode': 'Simple'
        }
    },
    '03_hunter_counts': {
        'varying': 'Number of Hunters',
        'fixed': {
            'Grid Size': '8×8',
            'Prey Policy': 'Random',
            'Reward Mode': 'Cooperative',
            'Boundary': 'Hard Walls',
            'State Mode': 'Simple'
        }
    },
    '04_prey_policies': {
        'varying': 'Prey Policy',
        'fixed': {
            'Grid Size': '8×8',
            'Hunters': 2,
            'Reward Mode': 'Cooperative',
            'Boundary': 'Hard Walls',
            'State Mode': 'Simple'
        }
    },
    '05_boundaries': {
        'varying': 'Boundary Type',
        'fixed': {
            'Grid Size': '8×8',
            'Hunters': 2,
            'Prey Policy': 'Random',
            'Reward Mode': 'Cooperative',
            'State Mode': 'Simple'
        }
    },
    '06_epsilon': {
        'varying': 'Epsilon Schedule',
        'fixed': {
            'Grid Size': '8×8',
            'Hunters': 2,
            'Prey Policy': 'Random',
            'Reward Mode': 'Cooperative',
            'Boundary': 'Hard Walls',
            'State Mode': 'Simple'
        }
    },
    '07_state_modes': {
        'varying': 'State Representation',
        'fixed': {
            'Grid Size': '8×8',
            'Hunters': 2,
            'Prey Policy': 'Random',
            'Reward Mode': 'Cooperative',
            'Boundary': 'Hard Walls'
        }
    }
}


def get_scenario_params(scenario_group: str) -> Tuple[str, Dict[str, Any]]:
    """Get varying param and fixed params for a scenario group."""
    if scenario_group in SCENARIO_PARAMS:
        return SCENARIO_PARAMS[scenario_group]['varying'], SCENARIO_PARAMS[scenario_group]['fixed']
    else:
        return "Scenario", {}
