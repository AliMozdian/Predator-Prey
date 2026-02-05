# predator_prey_rl/experiments/scenarios.py
"""
Comprehensive experiment scenarios from project documentation.
Implements all scenarios from Section 7 of the project document.
"""

from __future__ import annotations
from typing import List, Dict, Any
import os
from datetime import datetime

from utils.constants import EnvConfig
from agents.q_agent import QConfig
from experiments.train_with_metrics import run_complete_experiment
from experiments.metrics import MultiRunStats, ExperimentResult


class ExperimentScenarios:
    """Manages and runs all experiment scenarios."""
    
    def __init__(self, base_dir: str = "results/experiments"):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
    
    def _run_multi_seed(
        self,
        scenario_name: str,
        env_config,
        n_runs: int = 3,
        train_episodes: int = 5000,
        eval_episodes: int = 300,
        state_mode: str = "simple",
        q_config: QConfig | None = None,
        verbose: bool = True
    ) -> List[ExperimentResult]:
        """Run experiment with multiple seeds."""
        results = []
        
        if verbose:
            print(f"\n{'#'*70}")
            print(f"# Scenario: {scenario_name}")
            print(f"# Running {n_runs} seeds")
            print(f"{'#'*70}")
        
        for run in range(n_runs):
            seed = 42 + run * 100
            save_path = os.path.join(
                self.base_dir,
                scenario_name,
                f"run_{run}_seed_{seed}.json"
            )
            
            if verbose:
                print(f"\n--- Run {run + 1}/{n_runs} (seed={seed}) ---")
            
            result = run_complete_experiment(
                env_config=env_config,
                train_episodes=train_episodes,
                eval_episodes=eval_episodes,
                state_mode=state_mode,
                q_config=q_config,
                seed=seed,
                save_path=save_path,
                verbose=verbose
            )
            results.append(result)
        
        # Print multi-run summary
        if verbose:
            stats = MultiRunStats(results)
            stats.print_summary()
            
            # Save summary
            summary_path = os.path.join(self.base_dir, scenario_name, "summary.json")
            stats.save(summary_path)
        
        return results
    
    # ===== SCENARIO 1: Cooperative vs Selfish =====
    def scenario_coop_vs_selfish(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.1: Compare cooperative vs selfish reward modes.
        """
        results = {}
        
        # Cooperative
        cfg_coop = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        results['cooperative'] = self._run_multi_seed(
            scenario_name="01_coop_vs_selfish/cooperative",
            env_config=cfg_coop,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Selfish
        cfg_selfish = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="selfish"
        )
        results['selfish'] = self._run_multi_seed(
            scenario_name="01_coop_vs_selfish/selfish",
            env_config=cfg_selfish,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        return results
    
    # ===== SCENARIO 2: Grid Sizes =====
    def scenario_grid_sizes(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.2: Test different grid sizes.
        """
        results = {}
        
        for size in [6, 8, 10]:
            cfg = EnvConfig(
                width=size, height=size, n_hunters=2, max_steps=size*10,
                torus=False, prey_policy="random", reward_mode="cooperative"
            )
            results[f"{size}x{size}"] = self._run_multi_seed(
                scenario_name=f"02_grid_sizes/{size}x{size}",
                env_config=cfg,
                n_runs=n_runs,
                train_episodes=episodes,
                verbose=verbose
            )
        
        return results
    
    # ===== SCENARIO 3: Number of Hunters =====
    def scenario_hunter_counts(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.3: Test different numbers of hunters.
        """
        results = {}
        
        for n_hunters in [2, 3, 4]:
            cfg = EnvConfig(
                width=8, height=8, n_hunters=n_hunters, max_steps=80,
                torus=False, prey_policy="random", reward_mode="cooperative"
            )
            results[f"{n_hunters}_hunters"] = self._run_multi_seed(
                scenario_name=f"03_hunter_counts/{n_hunters}_hunters",
                env_config=cfg,
                n_runs=n_runs,
                train_episodes=episodes,
                verbose=verbose
            )
        
        return results
    
    # ===== SCENARIO 4: Prey Policies =====
    def scenario_prey_policies(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.4: Compare random vs flee prey.
        """
        results = {}
        
        # Random prey
        cfg_random = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        results['random'] = self._run_multi_seed(
            scenario_name="04_prey_policies/random",
            env_config=cfg_random,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Flee prey
        cfg_flee = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="flee", reward_mode="cooperative"
        )
        results['flee'] = self._run_multi_seed(
            scenario_name="04_prey_policies/flee",
            env_config=cfg_flee,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        return results
    
    # ===== SCENARIO 5: Boundaries =====
    def scenario_boundaries(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.5: Compare hard walls vs torus.
        """
        results = {}
        
        # Hard walls
        cfg_walls = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        results['walls'] = self._run_multi_seed(
            scenario_name="05_boundaries/walls",
            env_config=cfg_walls,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Torus
        cfg_torus = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=True, prey_policy="random", reward_mode="cooperative"
        )
        results['torus'] = self._run_multi_seed(
            scenario_name="05_boundaries/torus",
            env_config=cfg_torus,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        return results
    
    # ===== SCENARIO 6: Epsilon Schedules =====
    def scenario_epsilon_schedules(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Section 7.6: Compare epsilon decay strategies.
        """
        results = {}
        
        cfg = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        
        # Fast decay
        q_config_fast = QConfig(epsilon=0.3, epsilon_min=0.05, epsilon_decay=0.995)
        results['fast_decay'] = self._run_multi_seed(
            scenario_name="06_epsilon/fast_decay",
            env_config=cfg,
            q_config=q_config_fast,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Slow decay
        q_config_slow = QConfig(epsilon=0.3, epsilon_min=0.05, epsilon_decay=0.9995)
        results['slow_decay'] = self._run_multi_seed(
            scenario_name="06_epsilon/slow_decay",
            env_config=cfg,
            q_config=q_config_slow,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Fixed epsilon
        q_config_fixed = QConfig(epsilon=0.1, epsilon_min=0.1, epsilon_decay=1.0)
        results['fixed'] = self._run_multi_seed(
            scenario_name="06_epsilon/fixed",
            env_config=cfg,
            q_config=q_config_fixed,
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        return results
    
    # ===== SCENARIO 7: State Representations =====
    def scenario_state_modes(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Compare different state representations.
        """
        results = {}
        
        cfg = EnvConfig(
            width=8, height=8, n_hunters=2, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        
        # Simple state
        results['simple'] = self._run_multi_seed(
            scenario_name="07_state_modes/simple",
            env_config=cfg,
            state_mode="simple",
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        # Enhanced state
        results['enhanced'] = self._run_multi_seed(
            scenario_name="07_state_modes/enhanced",
            env_config=cfg,
            state_mode="enhanced",
            n_runs=n_runs,
            train_episodes=episodes,
            verbose=verbose
        )
        
        return results
    
    # ===== RUN ALL SCENARIOS =====
    def run_all_scenarios(
        self,
        n_runs: int = 3,
        episodes: int = 5000,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run all experiment scenarios.
        """
        print("\n" + "="*70)
        print(" RUNNING ALL EXPERIMENT SCENARIOS")
        print("="*70)
        print(f"Runs per scenario: {n_runs}")
        print(f"Episodes per run: {episodes}")
        print("="*70)
        
        all_results = {}
        
        all_results['coop_vs_selfish'] = self.scenario_coop_vs_selfish(n_runs, episodes, verbose)
        all_results['grid_sizes'] = self.scenario_grid_sizes(n_runs, episodes, verbose)
        all_results['hunter_counts'] = self.scenario_hunter_counts(n_runs, episodes, verbose)
        all_results['prey_policies'] = self.scenario_prey_policies(n_runs, episodes, verbose)
        all_results['boundaries'] = self.scenario_boundaries(n_runs, episodes, verbose)
        all_results['epsilon_schedules'] = self.scenario_epsilon_schedules(n_runs, episodes, verbose)
        all_results['state_modes'] = self.scenario_state_modes(n_runs, episodes, verbose)
        
        print("\n" + "="*70)
        print(" ALL SCENARIOS COMPLETE!")
        print("="*70)
        print(f"Results saved to: {self.base_dir}")
        
        return all_results
