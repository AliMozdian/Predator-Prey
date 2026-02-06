# predator_prey_rl/main_phase6.py
"""
Phase 6: Visualization & Plots
Generate publication-ready visualizations of experiment results.
"""

import sys
import os
from typing import List
from experiments.analyze_results import (
    load_scenario_results, 
    compare_scenarios,
    analyze_learning_curves
)
from visualization.plots import (
    plot_training_curves,
    plot_comparison_bars,
    plot_multi_scenario_comparison,
    create_summary_figure
)


def visualize_single_scenario(scenario_path: str, output_dir: str = "results/plots"):
    """Generate plots for a single scenario."""
    print(f"\n{'='*70}")
    print(f"Visualizing: {scenario_path}")
    print(f"{'='*70}")
    
    # Extract learning curves
    curves = analyze_learning_curves(scenario_path)
    
    if not curves:
        print(f"❌ No data found in {scenario_path}")
        return
    
    # Generate scenario name for titles
    scenario_name = os.path.basename(scenario_path)
    
    # Plot training curves
    save_path = os.path.join(output_dir, f"{scenario_name}_training.png")
    plot_training_curves(curves, title=scenario_name.replace('_', ' ').title(), 
                        save_path=save_path, show=False)
    
    print(f"✓ Training curves saved")


def visualize_scenario_comparison(
    base_dir: str,
    scenario_group: str,
    output_dir: str = "results/plots"
):
    """
    Visualize comparison within a scenario group.
    
    Args:
        base_dir: Base experiments directory
        scenario_group: e.g., "01_coop_vs_selfish", "02_grid_sizes"
        output_dir: Where to save plots
    """
    print(f"\n{'='*70}")
    print(f"Comparing: {scenario_group}")
    print(f"{'='*70}")
    
    # Find all scenarios in this group
    group_path = os.path.join(base_dir, scenario_group)
    
    if not os.path.exists(group_path):
        print(f"❌ Group not found: {group_path}")
        return
    
    scenarios = []
    for item in os.listdir(group_path):
        item_path = os.path.join(group_path, item)
        if os.path.isdir(item_path):
            scenarios.append(item)
    
    if not scenarios:
        print(f"❌ No scenarios found in {group_path}")
        return
    
    # Get full paths for comparison
    full_paths = [os.path.join(scenario_group, s) for s in scenarios]
    
    # Compare scenarios
    comparison = compare_scenarios(base_dir, full_paths)
    
    if not comparison:
        print("❌ No comparison data")
        return
    
    # Create comparison plots
    group_name = scenario_group.split('_', 1)[1] if '_' in scenario_group else scenario_group
    
    # Success rate comparison
    save_path = os.path.join(output_dir, f"{scenario_group}_success_rate.png")
    plot_comparison_bars(comparison, metric='success_rate',
                        title=f"{group_name.replace('_', ' ').title()} - Success Rate",
                        save_path=save_path, show=False)
    
    # Steps comparison
    if all('avg_steps_success' in comparison[s] for s in comparison):
        save_path = os.path.join(output_dir, f"{scenario_group}_steps.png")
        plot_comparison_bars(comparison, metric='avg_steps_success',
                            title=f"{group_name.replace('_', ' ').title()} - Efficiency",
                            save_path=save_path, show=False)
    
    # Reward comparison
    save_path = os.path.join(output_dir, f"{scenario_group}_reward.png")
    plot_comparison_bars(comparison, metric='avg_reward',
                        title=f"{group_name.replace('_', ' ').title()} - Reward",
                        save_path=save_path, show=False)
    
    print(f"✓ Comparison plots saved")


def visualize_learning_comparison(
    base_dir: str,
    scenarios: List[str],
    group_name: str,
    output_dir: str = "results/plots"
):
    """
    Plot learning curves of multiple scenarios on same axes.
    
    Args:
        base_dir: Base experiments directory
        scenarios: List of scenario paths (relative to base_dir)
        group_name: Name for the comparison
        output_dir: Where to save
    """
    print(f"\n{'='*70}")
    print(f"Learning Curve Comparison: {group_name}")
    print(f"{'='*70}")
    
    # Load curves for each scenario
    scenario_curves = []
    for scenario in scenarios:
        full_path = os.path.join(base_dir, scenario)
        curves = analyze_learning_curves(full_path)
        if curves:
            name = os.path.basename(scenario).replace('_', ' ').title()
            scenario_curves.append((name, curves))
    
    if not scenario_curves:
        print("❌ No curve data found")
        return
    
    # Plot comparisons for each metric
    for metric in ['success_rate', 'avg_steps', 'avg_reward']:
        save_path = os.path.join(output_dir, f"{group_name}_{metric}_comparison.png")
        plot_multi_scenario_comparison(
            scenario_curves,
            metric=metric,
            title=f"{group_name.replace('_', ' ').title()} - {metric.replace('_', ' ').title()}",
            save_path=save_path,
            show=False
        )
    
    print(f"✓ Learning curve comparisons saved")


def create_comprehensive_summary(
    base_dir: str = "results/experiments",
    output_dir: str = "results/plots"
):
    """Create comprehensive summary figure of all experiments."""
    print(f"\n{'='*70}")
    print("Creating Comprehensive Summary")
    print(f"{'='*70}")
    
    # Find all scenario directories
    all_scenarios = []
    for root, dirs, files in os.walk(base_dir):
        has_results = any(f.endswith("_config.json") for f in files)
        if has_results:
            rel_path = os.path.relpath(root, base_dir)
            all_scenarios.append(rel_path)
    
    if not all_scenarios:
        print("❌ No scenarios found")
        return
    
    # Compare all scenarios
    comparison = compare_scenarios(base_dir, all_scenarios)
    
    if not comparison:
        print("❌ No comparison data")
        return
    
    # Create summary figure
    save_path = os.path.join(output_dir, "comprehensive_summary.png")
    create_summary_figure(comparison, save_path=save_path, show=False)
    
    print(f"✓ Comprehensive summary saved")


def visualize_all_experiments(base_dir: str = "results/experiments"):
    """Generate all visualizations for all experiments."""
    print("\n" + "="*70)
    print("GENERATING ALL VISUALIZATIONS")
    print("="*70)
    
    output_dir = "results/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # Scenario groups to visualize
    groups = [
        "01_coop_vs_selfish",
        "02_grid_sizes",
        "03_hunter_counts",
        "04_prey_policies",
        "05_boundaries",
        "06_epsilon",
        "07_state_modes"
    ]
    
    # 1. Individual scenario comparisons
    for group in groups:
        group_path = os.path.join(base_dir, group)
        if os.path.exists(group_path):
            visualize_scenario_comparison(base_dir, group, output_dir)
    
    # 2. Learning curve comparisons for key scenarios
    print(f"\n{'='*70}")
    print("Creating Learning Curve Comparisons")
    print(f"{'='*70}")
    
    # Cooperative vs Selfish
    if os.path.exists(os.path.join(base_dir, "01_coop_vs_selfish")):
        visualize_learning_comparison(
            base_dir,
            ["01_coop_vs_selfish/cooperative", "01_coop_vs_selfish/selfish"],
            "coop_vs_selfish",
            output_dir
        )
    
    # Random vs Flee
    if os.path.exists(os.path.join(base_dir, "04_prey_policies")):
        visualize_learning_comparison(
            base_dir,
            ["04_prey_policies/random", "04_prey_policies/flee"],
            "prey_policies",
            output_dir
        )
    
    # Simple vs Enhanced
    if os.path.exists(os.path.join(base_dir, "07_state_modes")):
        visualize_learning_comparison(
            base_dir,
            ["07_state_modes/simple", "07_state_modes/enhanced"],
            "state_modes",
            output_dir
        )
    
    # 3. Comprehensive summary
    create_comprehensive_summary(base_dir, output_dir)
    
    print("\n" + "="*70)
    print("✓ ALL VISUALIZATIONS COMPLETE!")
    print("="*70)
    print(f"\nPlots saved to: {output_dir}")
    print("\nGenerated files:")
    for file in sorted(os.listdir(output_dir)):
        if file.endswith('.png'):
            print(f"  - {file}")


def quick_visualization_demo():
    """Quick demo of visualization capabilities."""
    print("\n" + "="*70)
    print("QUICK VISUALIZATION DEMO")
    print("="*70)
    
    base_dir = "results/experiments"
    
    # Check if experiments exist
    if not os.path.exists(base_dir):
        print(f"❌ No experiments found in {base_dir}")
        print("   Run experiments first: python main_phase5.py single")
        return
    
    # Try to visualize first available scenario
    for root, dirs, files in os.walk(base_dir):
        has_results = any(f.endswith("_config.json") for f in files)
        if has_results:
            print(f"\nVisualizing: {root}")
            visualize_single_scenario(root, "results/plots/demo")
            print("\n✓ Demo complete! Check results/plots/demo/")
            return
    
    print("❌ No scenario data found")


def main():
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        commands = {
            'demo': quick_visualization_demo,
            'all': visualize_all_experiments,
            'summary': lambda: create_comprehensive_summary(),
        }
        
        if command in commands:
            commands[command]()
        elif command.startswith('group:'):
            # Visualize specific group: python main_phase6.py group:01_coop_vs_selfish
            group = command.split(':', 1)[1]
            visualize_scenario_comparison("results/experiments", group)
        else:
            print(f"Unknown command: {command}")
            print(f"Available: {', '.join(commands.keys())}, group:<name>")
    else:
        print("\n" + "="*70)
        print("PHASE 6: Visualization & Plots")
        print("="*70)
        print("\nAvailable commands:")
        print("  demo       - Quick demo with one scenario")
        print("  all        - Generate ALL visualizations")
        print("  summary    - Create comprehensive summary figure")
        print("  group:NAME - Visualize specific scenario group")
        print("\nUsage: python main_phase6.py <command>")
        print("\nRecommended: Start with 'demo', then run 'all'")
        print("="*70)
        
        print("\nRunning demo by default...\n")
        quick_visualization_demo()


if __name__ == "__main__":
    main()
 