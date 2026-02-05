# predator_prey_rl/experiments/analyze_results.py
"""
Utilities for analyzing saved experiment results.
"""

from __future__ import annotations
import os
import json
from typing import List, Dict, Any
import numpy as np
from experiments.metrics import ExperimentResult, MultiRunStats


def load_scenario_results(scenario_path: str) -> List[ExperimentResult]:
    """Load all results from a scenario directory."""
    results = []
    
    if not os.path.exists(scenario_path):
        print(f"Warning: Scenario path does not exist: {scenario_path}")
        return results
    
    # Find all base result files (not _config.json or _metrics.json)
    seen_base_files = set()
    
    for filename in os.listdir(scenario_path):
        # Skip summary and non-result files
        if filename == "summary.json" or not filename.endswith(".json"):
            continue
        
        # Skip the _config and _metrics files, we only want base files
        if filename.endswith("_config.json") or filename.endswith("_metrics.json"):
            continue
        
        # This is a base file like "run_0_seed_42.json"
        if filename.startswith("run_") and filename.endswith(".json"):
            filepath = os.path.join(scenario_path, filename)
            
            # Avoid loading the same file twice
            if filepath in seen_base_files:
                continue
            seen_base_files.add(filepath)
            
            try:
                result = ExperimentResult.load(filepath)
                results.append(result)
            except Exception as e:
                print(f"Warning: Could not load {filepath}: {e}")
    
    return results


def compare_scenarios(base_dir: str, scenario_names: List[str]) -> Dict[str, Any]:
    """
    Compare multiple scenarios.
    
    Args:
        base_dir: Base experiments directory
        scenario_names: List of scenario subdirectories to compare
    
    Returns:
        Comparison statistics
    """
    comparison = {}
    
    for name in scenario_names:
        path = os.path.join(base_dir, name)
        results = load_scenario_results(path)
        
        if results:
            stats = MultiRunStats(results)
            comparison[name] = stats.get_summary()
        else:
            print(f"Warning: No results found for {name}")
    
    return comparison


def print_scenario_comparison(comparison: Dict[str, Any]):
    """Print formatted scenario comparison."""
    print("\n" + "="*70)
    print("SCENARIO COMPARISON")
    print("="*70)
    
    # Header
    print(f"\n{'Scenario':<30} {'Success Rate':<20} {'Avg Steps':<20}")
    print("-"*70)
    
    # Data
    for name, stats in comparison.items():
        success = stats['success_rate']
        success_str = f"{success['mean']:.3f} ± {success['std']:.3f}"
        
        if 'avg_steps_success' in stats:
            steps = stats['avg_steps_success']
            steps_str = f"{steps['mean']:.2f} ± {steps['std']:.2f}"
        else:
            steps_str = "N/A"
        
        print(f"{name:<30} {success_str:<20} {steps_str:<20}")
    
    print("="*70)


def find_best_run(scenario_path: str, metric: str = 'success_rate') -> ExperimentResult:
    """
    Find the best run in a scenario based on a metric.
    
    Args:
        scenario_path: Path to scenario directory
        metric: Metric to optimize ('success_rate', 'avg_steps_success', 'avg_reward')
    
    Returns:
        Best ExperimentResult
    """
    results = load_scenario_results(scenario_path)
    
    if not results:
        raise ValueError(f"No results found in {scenario_path}")
    
    # Determine if higher or lower is better
    maximize = metric != 'avg_steps_success'
    
    best_result = results[0]
    best_value = best_result.eval_metrics[metric]
    
    for result in results[1:]:
        value = result.eval_metrics[metric]
        
        if maximize:
            if value > best_value:
                best_value = value
                best_result = result
        else:
            if value < best_value:
                best_value = value
                best_result = result
    
    return best_result


def analyze_learning_curves(scenario_path: str) -> Dict[str, List[float]]:
    """
    Extract learning curves from all runs in a scenario.
    
    Returns:
        Dictionary with averaged learning curves
    """
    results = load_scenario_results(scenario_path)
    
    if not results:
        return {}
    
    # Collect curves from all runs
    all_success_rates = []
    all_avg_steps = []
    all_avg_rewards = []
    
    for result in results:
        metrics = result.training_metrics
        all_success_rates.append(metrics.get_success_rate(window=100))
        all_avg_steps.append(metrics.get_avg_steps(window=100))
        all_avg_rewards.append(metrics.get_avg_reward(window=100))
    
    # Find minimum length
    min_len = min(len(sr) for sr in all_success_rates)
    
    # Truncate all to same length and average
    curves = {
        'success_rate': np.mean([sr[:min_len] for sr in all_success_rates], axis=0).tolist(),
        'avg_steps': np.mean([steps[:min_len] for steps in all_avg_steps], axis=0).tolist(),
        'avg_reward': np.mean([reward[:min_len] for reward in all_avg_rewards], axis=0).tolist(),
        'episodes': list(range(min_len))
    }
    
    return curves


def generate_report(base_dir: str, output_file: str = "results/analysis_report.txt"):
    """Generate a comprehensive text report of all experiments."""
    
    report_lines = []
    report_lines.append("="*70)
    report_lines.append("EXPERIMENT ANALYSIS REPORT")
    report_lines.append("="*70)
    report_lines.append("")
    
    # Find all scenario directories
    scenarios = []
    if os.path.exists(base_dir):
        for root, dirs, files in os.walk(base_dir):
            # Check if this directory has result files
            has_results = any(
                f.startswith("run_") and f.endswith(".json") and 
                not f.endswith("_config.json") and 
                not f.endswith("_metrics.json")
                for f in files
            )
            
            if has_results:
                rel_path = os.path.relpath(root, base_dir)
                scenarios.append(rel_path)
    
    if not scenarios:
        report_lines.append("No experiment results found!")
        report = "\n".join(report_lines)
        print(report)
        
        # Still save the report
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
        with open(output_file, 'w') as f:
            f.write(report)
        return
    
    # Analyze each scenario
    for scenario in sorted(scenarios):
        scenario_path = os.path.join(base_dir, scenario)
        results = load_scenario_results(scenario_path)
        
        if not results:
            continue
        
        stats = MultiRunStats(results)
        summary = stats.get_summary()
        
        report_lines.append(f"\n{scenario}")
        report_lines.append("-" * len(scenario))
        report_lines.append(f"Runs: {summary['n_runs']}")
        
        sr = summary['success_rate']
        report_lines.append(f"Success Rate: {sr['mean']:.3f} ± {sr['std']:.3f} "
                          f"(range: {sr['min']:.3f} - {sr['max']:.3f})")
        
        if 'avg_steps_success' in summary:
            steps = summary['avg_steps_success']
            report_lines.append(f"Avg Steps:    {steps['mean']:.2f} ± {steps['std']:.2f} "
                              f"(range: {steps['min']:.2f} - {steps['max']:.2f})")
        
        reward = summary['avg_reward']
        report_lines.append(f"Avg Reward:   {reward['mean']:.2f} ± {reward['std']:.2f} "
                          f"(range: {reward['min']:.2f} - {reward['max']:.2f})")
        report_lines.append("")
    
    report_lines.append("="*70)
    
    # Write and print report
    report = "\n".join(report_lines)
    
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(report)
    
    print(report)
    print(f"\nReport saved to: {output_file}")


def export_to_csv(scenario_path: str, output_file: str):
    """Export scenario results to CSV for analysis in Excel/etc."""
    results = load_scenario_results(scenario_path)
    
    if not results:
        print(f"No results found in {scenario_path}")
        return
    
    import csv
    
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            'run', 'seed', 'success_rate', 'avg_steps_success', 
            'avg_reward', 'timestamp'
        ])
        
        # Data
        for i, result in enumerate(results):
            writer.writerow([
                i,
                result.seed,
                result.eval_metrics['success_rate'],
                result.eval_metrics['avg_steps_success'],
                result.eval_metrics['avg_reward'],
                result.timestamp
            ])
    
    print(f"Results exported to: {output_file}")
