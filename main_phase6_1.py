# predator_prey_rl/main_phase6_enhanced.py
"""
Phase 6 Enhanced: Visualization with Clear Parameter Annotations
"""

import sys
import os
from experiments.analyze_results import (
    load_scenario_results, 
    compare_scenarios,
    analyze_learning_curves
)
from visualization.enhanced_plots import (
    plot_comparison_with_params,
    plot_learning_curves_with_params,
    get_scenario_params
)
from visualization.plots import create_summary_figure


def visualize_scenario_comparison_enhanced(
    base_dir: str,
    scenario_group: str,
    output_dir: str = "results/plots"
):
    """
    Visualize comparison with parameter annotations.
    """
    print(f"\n{'='*70}")
    print(f"Comparing: {scenario_group}")
    print(f"{'='*70}")
    
    # Find scenarios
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
        print(f"❌ No scenarios found")
        return
    
    # Get full paths
    full_paths = [os.path.join(scenario_group, s) for s in scenarios]
    
    # Compare
    comparison = compare_scenarios(base_dir, full_paths)
    
    if not comparison:
        print("❌ No comparison data")
        return
    
    # Get parameters
    varying_param, fixed_params = get_scenario_params(scenario_group)
    
    # Create plots with parameters
    for metric in ['success_rate', 'avg_steps_success', 'avg_reward']:
        if metric == 'avg_steps_success' and not all(metric in comparison[s] for s in comparison):
            continue
        
        save_path = os.path.join(output_dir, f"{scenario_group}_{metric}.png")
        plot_comparison_with_params(
            comparison,
            metric=metric,
            title=f"{varying_param} Comparison",
            fixed_params=fixed_params,
            varying_param=varying_param,
            save_path=save_path,
            show=False
        )
    
    print(f"✓ Enhanced plots saved")


def visualize_learning_comparison_enhanced(
    base_dir: str,
    scenarios: list[str],
    group_name: str,
    output_dir: str = "results/plots"
):
    """
    Plot learning curves with parameter annotations.
    """
    print(f"\n{'='*70}")
    print(f"Learning Comparison: {group_name}")
    print(f"{'='*70}")
    
    # Load curves
    scenario_curves = []
    for scenario in scenarios:
        full_path = os.path.join(base_dir, scenario)
        curves = analyze_learning_curves(full_path)
        if curves:
            name = os.path.basename(scenario).replace('_', ' ').title()
            scenario_curves.append((name, curves))
    
    if not scenario_curves:
        print("❌ No curve data")
        return
    
    # Get parameters
    group_id = scenarios[0].split('/')[0] if '/' in scenarios[0] else scenarios[0].split('\\')[0]
    varying_param, fixed_params = get_scenario_params(group_id)
    
    # Plot with parameters
    for metric in ['success_rate', 'avg_steps', 'avg_reward']:
        save_path = os.path.join(output_dir, f"{group_name}_{metric}_comparison.png")
        plot_learning_curves_with_params(
            scenario_curves,
            metric=metric,
            title=f"{group_name.replace('_', ' ').title()} - Learning Progress",
            fixed_params=fixed_params,
            varying_param=varying_param,
            save_path=save_path,
            show=False
        )
    
    print(f"✓ Learning curves saved")


def visualize_all_enhanced(base_dir: str = "results/experiments"):
    """Generate all enhanced visualizations."""
    print("\n" + "="*70)
    print("GENERATING ENHANCED VISUALIZATIONS")
    print("="*70)
    print("(With clear parameter annotations)")
    
    output_dir = "results/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # Scenario groups
    groups = [
        "01_coop_vs_selfish",
        "02_grid_sizes",
        "03_hunter_counts",
        "04_prey_policies",
        "05_boundaries",
        "06_epsilon",
        "07_state_modes"
    ]
    
    # 1. Enhanced comparisons
    for group in groups:
        if os.path.exists(os.path.join(base_dir, group)):
            visualize_scenario_comparison_enhanced(base_dir, group, output_dir)
    
    # 2. Enhanced learning curves
    print(f"\n{'='*70}")
    print("Creating Enhanced Learning Curves")
    print(f"{'='*70}")
    
    # Key comparisons with parameters
    comparisons = [
        (["01_coop_vs_selfish/cooperative", "01_coop_vs_selfish/selfish"], "coop_vs_selfish"),
        (["04_prey_policies/random", "04_prey_policies/flee"], "prey_policies"),
        (["07_state_modes/simple", "07_state_modes/enhanced"], "state_modes"),
    ]
    
    for scenarios, name in comparisons:
        if all(os.path.exists(os.path.join(base_dir, s)) for s in scenarios):
            visualize_learning_comparison_enhanced(base_dir, scenarios, name, output_dir)
    
    # 3. Summary (no changes needed)
    print(f"\n{'='*70}")
    print("Creating Summary")
    print(f"{'='*70}")
    
    all_scenarios = []
    for root, dirs, files in os.walk(base_dir):
        has_results = any(f.endswith("_config.json") for f in files)
        if has_results:
            rel_path = os.path.relpath(root, base_dir)
            all_scenarios.append(rel_path)
    
    if all_scenarios:
        comparison = compare_scenarios(base_dir, all_scenarios)
        if comparison:
            save_path = os.path.join(output_dir, "comprehensive_summary.png")
            create_summary_figure(comparison, save_path=save_path, show=False)
            print("✓ Summary saved")
    
    print("\n" + "="*70)
    print("✓ ALL ENHANCED VISUALIZATIONS COMPLETE!")
    print("="*70)
    print(f"\nPlots saved to: {output_dir}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'all':
        visualize_all_enhanced()
    else:
        print("\n" + "="*70)
        print("ENHANCED VISUALIZATION GENERATOR")
        print("="*70)
        print("\nGenerates plots with clear parameter annotations.")
        print("\nUsage: python main_phase6_enhanced.py all")
        print("\nRunning enhanced visualization...")
        visualize_all_enhanced()


if __name__ == "__main__":
    main()
