# predator_prey_rl/main_phase5.py
"""
Phase 5: Comprehensive Experiments & Analysis
Run systematic experiments, collect metrics, and prepare for visualization.
"""

import sys
import os
from utils.constants import EnvConfig
from env.environment import Environment
from agents.q_agent import QConfig
from experiments.scenarios import ExperimentScenarios
from experiments.train_with_metrics import run_complete_experiment, train_with_metrics, evaluate_with_metrics
from experiments.baselines import compare_all_baselines


def quick_test():
    """Quick test to verify Phase 5 features work."""
    print("\n" + "="*70)
    print("PHASE 5 QUICK TEST")
    print("="*70)
    
    print("\n1. Testing metrics tracking...")
    cfg = EnvConfig(width=6, height=6, n_hunters=2, max_steps=50)
    env = Environment(cfg, seed=42)
    agents, metrics = train_with_metrics(env, episodes=100, verbose=False)
    assert len(metrics.episode_metrics) == 100
    print("   ✓ Metrics tracking works!")
    
    print("\n2. Testing experiment result saving...")
    result = run_complete_experiment(
        env_config=cfg,
        train_episodes=100,
        eval_episodes=50,
        seed=42,
        save_path="results/test_experiment.json",
        verbose=False
    )
    assert os.path.exists("results/test_experiment_config.json")
    assert os.path.exists("results/test_experiment_metrics.json")
    print("   ✓ Experiment saving works!")
    
    print("\n3. Testing baseline comparisons...")
    env_eval = Environment(cfg, seed=999)
    baseline_results = compare_all_baselines(
        env_eval,
        agents,
        episodes=50,
        verbose=False
    )
    assert 'random' in baseline_results
    assert 'greedy' in baseline_results
    assert 'qlearning' in baseline_results
    print("   ✓ Baseline comparisons work!")
    
    print("\n" + "="*70)
    print("✓ All Phase 5 features working correctly!")
    print("="*70)


def run_single_scenario():
    """Run a single scenario quickly (for testing)."""
    print("\n" + "="*70)
    print("SINGLE SCENARIO TEST")
    print("="*70)
    
    scenarios = ExperimentScenarios(base_dir="results/experiments")
    
    print("\nRunning Cooperative vs Selfish scenario...")
    print("(2 runs, 1000 episodes each)")
    
    results = scenarios.scenario_coop_vs_selfish(
        n_runs=2,
        episodes=1000,
        verbose=True
    )
    
    print("\n✓ Single scenario complete!")
    print(f"Results saved to: results/experiments/01_coop_vs_selfish/")


def run_key_scenarios():
    """Run only the most important scenarios (faster than all)."""
    print("\n" + "="*70)
    print("RUNNING KEY SCENARIOS")
    print("="*70)
    print("This will run 3 important scenario comparisons:")
    print("  1. Cooperative vs Selfish")
    print("  2. Random vs Flee Prey")
    print("  3. Grid Sizes")
    print("\nEach scenario: 3 runs × 3000 episodes")
    print("Estimated time: ~15-20 minutes")
    print("="*70)
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    scenarios = ExperimentScenarios(base_dir="results/experiments")
    
    # Scenario 1: Cooperative vs Selfish
    print("\n" + "="*70)
    print("SCENARIO 1/3: Cooperative vs Selfish")
    scenarios.scenario_coop_vs_selfish(n_runs=3, episodes=3000)
    
    # Scenario 2: Prey Policies
    print("\n" + "="*70)
    print("SCENARIO 2/3: Random vs Flee Prey")
    scenarios.scenario_prey_policies(n_runs=3, episodes=3000)
    
    # Scenario 3: Grid Sizes
    print("\n" + "="*70)
    print("SCENARIO 3/3: Grid Sizes")
    scenarios.scenario_grid_sizes(n_runs=3, episodes=3000)
    
    print("\n" + "="*70)
    print("✓ KEY SCENARIOS COMPLETE!")
    print("="*70)
    print(f"Results saved to: results/experiments/")


def run_all_scenarios():
    """Run all experiment scenarios (this will take a while!)."""
    print("\n" + "="*70)
    print("RUNNING ALL SCENARIOS")
    print("="*70)
    print("This will run ALL 7 scenario categories:")
    print("  1. Cooperative vs Selfish")
    print("  2. Grid Sizes (3 sizes)")
    print("  3. Hunter Counts (3 counts)")
    print("  4. Prey Policies (random vs flee)")
    print("  5. Boundaries (walls vs torus)")
    print("  6. Epsilon Schedules (3 strategies)")
    print("  7. State Representations (simple vs enhanced)")
    print("\nTotal: ~30 different configurations")
    print("Each: 3 runs × 5000 episodes")
    print("Estimated time: 2-3 hours")
    print("="*70)
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    scenarios = ExperimentScenarios(base_dir="results/experiments")
    results = scenarios.run_all_scenarios(n_runs=3, episodes=5000, verbose=True)
    
    print("\n" + "="*70)
    print("✓ ALL SCENARIOS COMPLETE!")
    print("="*70)
    print(f"Results saved to: results/experiments/")
    print("\nNext steps:")
    print("  - Run Phase 6 to generate visualizations")
    print("  - Analyze results for your report")


def baseline_comparison():
    """Quick baseline comparison demo."""
    print("\n" + "="*70)
    print("BASELINE COMPARISON")
    print("="*70)
    
    # Train Q-learning agents
    print("\nTraining Q-learning agents...")
    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=80)
    env_train = Environment(cfg, seed=42)
    agents, _ = train_with_metrics(env_train, episodes=3000, verbose=True)
    
    # Compare with baselines
    print("\nComparing with baselines...")
    env_eval = Environment(cfg, seed=999)
    results = compare_all_baselines(
        env_eval,
        agents,
        episodes=300,
        verbose=True
    )
    
    # Print improvement report
    from experiments.baselines import print_improvement_report
    print_improvement_report(results)


def custom_experiment():
    """Run a custom experiment with user-defined parameters."""
    print("\n" + "="*70)
    print("CUSTOM EXPERIMENT")
    print("="*70)
    
    # Get user input
    print("\nConfigure your experiment:")
    
    grid_size = int(input("Grid size (e.g., 8): ") or "8")
    n_hunters = int(input("Number of hunters (e.g., 2): ") or "2")
    prey_policy = input("Prey policy (random/flee) [random]: ") or "random"
    reward_mode = input("Reward mode (cooperative/selfish) [cooperative]: ") or "cooperative"
    torus = input("Torus boundaries? (y/n) [n]: ").lower() == 'y'
    
    episodes = int(input("Training episodes (e.g., 3000): ") or "3000")
    n_runs = int(input("Number of runs (e.g., 3): ") or "3")
    
    # Create config
    cfg = EnvConfig(
        width=grid_size,
        height=grid_size,
        n_hunters=n_hunters,
        max_steps=grid_size * 10,
        prey_policy=prey_policy,
        reward_mode=reward_mode,
        torus=torus
    )
    
    print(f"\nRunning {n_runs} experiments with {episodes} episodes each...")
    
    # Run experiment
    scenarios = ExperimentScenarios(base_dir="results/experiments")
    results = scenarios._run_multi_seed(
        scenario_name=f"custom/{grid_size}x{grid_size}_{n_hunters}h_{prey_policy}_{reward_mode}",
        env_config=cfg,
        n_runs=n_runs,
        train_episodes=episodes,
        verbose=True
    )
    
    print("\n✓ Custom experiment complete!")


def main():
    """Main menu for Phase 5."""
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        commands = {
            'quick': quick_test,
            'single': run_single_scenario,
            'key': run_key_scenarios,
            'all': run_all_scenarios,
            'baseline': baseline_comparison,
            'custom': custom_experiment,
        }
        
        if command in commands:
            commands[command]()
        else:
            print(f"Unknown command: {command}")
            print(f"Available: {', '.join(commands.keys())}")
    else:
        print("\n" + "="*70)
        print("PHASE 5: Comprehensive Experiments & Analysis")
        print("="*70)
        print("\nAvailable commands:")
        print("  quick     - Quick test of Phase 5 features (~30 seconds)")
        print("  single    - Run one scenario as a test (~2 minutes)")
        print("  key       - Run 3 key scenarios (~15-20 minutes)")
        print("  all       - Run ALL scenarios (~2-3 hours)")
        print("  baseline  - Baseline comparison demo (~5 minutes)")
        print("  custom    - Custom experiment with your parameters")
        print("\nUsage: python main_phase5.py <command>")
        print("\nRecommended: Start with 'quick', then 'key', then 'all'")
        print("="*70)
        
        print("\nRunning quick test by default...\n")
        quick_test()


if __name__ == "__main__":
    main()
