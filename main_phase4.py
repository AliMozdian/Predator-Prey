# predator_prey_rl/main_phase4.py
"""
Phase 4: Testing enhanced features
- Flee prey policy
- Cooperative vs Selfish rewards
- Enhanced state representation
- Different grid sizes and hunter counts
"""

from utils.constants import EnvConfig
from env.environment import Environment
from agents.q_agent import QConfig
from experiments.train_qlearning import train_qlearning, evaluate_greedy

import numpy as np


def test_prey_policies():
    """Test random vs flee prey behavior."""
    print("\n" + "="*70)
    print("TEST 1: Random vs Flee Prey Policy")
    print("="*70)
    
    episodes = 3000
    
    # Random prey
    print("\n--- Training with RANDOM prey ---")
    cfg_random = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="random", reward_mode="cooperative"
    )
    env_train = Environment(cfg_random, seed=42)
    agents_random = train_qlearning(env_train, episodes=episodes, state_mode="simple")
    
    env_eval = Environment(cfg_random, seed=999)
    stats_random = evaluate_greedy(env_eval, agents_random, episodes=300, state_mode="simple")
    
    # Flee prey
    print("\n--- Training with FLEE prey ---")
    cfg_flee = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="flee", reward_mode="cooperative"
    )
    env_train = Environment(cfg_flee, seed=42)
    agents_flee = train_qlearning(env_train, episodes=episodes, state_mode="simple")
    
    env_eval = Environment(cfg_flee, seed=999)
    stats_flee = evaluate_greedy(env_eval, agents_flee, episodes=300, state_mode="simple")
    
    print("\n" + "-"*70)
    print("COMPARISON:")
    print(f"Random Prey: success={stats_random.success_rate:.3f}, steps={stats_random.avg_steps_success:.2f}")
    print(f"Flee Prey:   success={stats_flee.success_rate:.3f}, steps={stats_flee.avg_steps_success:.2f}")
    print("-"*70)


def test_reward_modes():
    """Test cooperative vs selfish reward schemes."""
    print("\n" + "="*70)
    print("TEST 2: Cooperative vs Selfish Rewards")
    print("="*70)
    
    episodes = 3000
    
    # Cooperative
    print("\n--- Training with COOPERATIVE rewards ---")
    cfg_coop = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="random", reward_mode="cooperative"
    )
    env_train = Environment(cfg_coop, seed=42)
    agents_coop = train_qlearning(env_train, episodes=episodes, state_mode="simple")
    
    env_eval = Environment(cfg_coop, seed=999)
    stats_coop = evaluate_greedy(env_eval, agents_coop, episodes=300, state_mode="simple")
    
    # Selfish
    print("\n--- Training with SELFISH rewards ---")
    cfg_selfish = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="random", reward_mode="selfish"
    )
    env_train = Environment(cfg_selfish, seed=42)
    agents_selfish = train_qlearning(env_train, episodes=episodes, state_mode="simple")
    
    env_eval = Environment(cfg_selfish, seed=999)
    stats_selfish = evaluate_greedy(env_eval, agents_selfish, episodes=300, state_mode="simple")
    
    print("\n" + "-"*70)
    print("COMPARISON:")
    print(f"Cooperative: success={stats_coop.success_rate:.3f}, steps={stats_coop.avg_steps_success:.2f}")
    print(f"Selfish:     success={stats_selfish.success_rate:.3f}, steps={stats_selfish.avg_steps_success:.2f}")
    print("-"*70)


def test_state_representations():
    """Test simple vs enhanced state representation."""
    print("\n" + "="*70)
    print("TEST 3: Simple vs Enhanced State Representation")
    print("="*70)
    
    episodes = 3000
    
    # Simple state (9 states)
    print("\n--- Training with SIMPLE state (9 states) ---")
    cfg = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="random", reward_mode="cooperative"
    )
    env_train = Environment(cfg, seed=42)
    agents_simple = train_qlearning(env_train, episodes=episodes, state_mode="simple")
    
    env_eval = Environment(cfg, seed=999)
    stats_simple = evaluate_greedy(env_eval, agents_simple, episodes=300, state_mode="simple")
    
    # Enhanced state (100 states)
    print("\n--- Training with ENHANCED state (100 states) ---")
    env_train = Environment(cfg, seed=42)
    agents_enhanced = train_qlearning(env_train, episodes=episodes, state_mode="enhanced")
    
    env_eval = Environment(cfg, seed=999)
    stats_enhanced = evaluate_greedy(env_eval, agents_enhanced, episodes=300, state_mode="enhanced")
    
    print("\n" + "-"*70)
    print("COMPARISON:")
    print(f"Simple (9 states):     success={stats_simple.success_rate:.3f}, steps={stats_simple.avg_steps_success:.2f}")
    print(f"Enhanced (100 states): success={stats_enhanced.success_rate:.3f}, steps={stats_enhanced.avg_steps_success:.2f}")
    print("-"*70)


def test_grid_sizes():
    """Test different grid sizes."""
    print("\n" + "="*70)
    print("TEST 4: Different Grid Sizes")
    print("="*70)
    
    episodes = 3000
    results = []
    
    for size in [6, 8, 10]:
        print(f"\n--- Training on {size}×{size} grid ---")
        cfg = EnvConfig(
            width=size, height=size, n_hunters=2, max_steps=size*10,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        env_train = Environment(cfg, seed=42)
        agents = train_qlearning(env_train, episodes=episodes, state_mode="simple", verbose=False)
        
        env_eval = Environment(cfg, seed=999)
        stats = evaluate_greedy(env_eval, agents, episodes=300, state_mode="simple", verbose=False)
        results.append((size, stats))
        print(f"Grid {size}×{size}: success={stats.success_rate:.3f}, steps={stats.avg_steps_success:.2f}")
    
    print("\n" + "-"*70)
    print("SUMMARY:")
    for size, stats in results:
        print(f"{size}×{size}: success={stats.success_rate:.3f}, avg_steps={stats.avg_steps_success:.2f}")
    print("-"*70)


def test_hunter_counts():
    """Test different numbers of hunters."""
    print("\n" + "="*70)
    print("TEST 5: Different Numbers of Hunters")
    print("="*70)
    
    episodes = 3000
    results = []
    
    for n_hunters in [2, 3, 4]:
        print(f"\n--- Training with {n_hunters} hunters ---")
        cfg = EnvConfig(
            width=8, height=8, n_hunters=n_hunters, max_steps=80,
            torus=False, prey_policy="random", reward_mode="cooperative"
        )
        env_train = Environment(cfg, seed=42)
        agents = train_qlearning(env_train, episodes=episodes, state_mode="simple", verbose=False)
        
        env_eval = Environment(cfg, seed=999)
        stats = evaluate_greedy(env_eval, agents, episodes=300, state_mode="simple", verbose=False)
        results.append((n_hunters, stats))
        print(f"{n_hunters} hunters: success={stats.success_rate:.3f}, steps={stats.avg_steps_success:.2f}")
    
    print("\n" + "-"*70)
    print("SUMMARY:")
    for n_hunters, stats in results:
        print(f"{n_hunters} hunters: success={stats.success_rate:.3f}, avg_steps={stats.avg_steps_success:.2f}")
    print("-"*70)


def test_torus_vs_walls():
    """Test torus boundaries vs hard walls."""
    print("\n" + "="*70)
    print("TEST 6: Torus vs Hard Walls")
    print("="*70)
    
    episodes = 3000
    
    # Hard walls
    print("\n--- Training with HARD WALLS ---")
    cfg_walls = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=False, prey_policy="random", reward_mode="cooperative"
    )
    env_train = Environment(cfg_walls, seed=42)
    agents_walls = train_qlearning(env_train, episodes=episodes, state_mode="simple", verbose=False)
    
    env_eval = Environment(cfg_walls, seed=999)
    stats_walls = evaluate_greedy(env_eval, agents_walls, episodes=300, state_mode="simple", verbose=False)
    
    # Torus
    print("\n--- Training with TORUS ---")
    cfg_torus = EnvConfig(
        width=8, height=8, n_hunters=2, max_steps=80,
        torus=True, prey_policy="random", reward_mode="cooperative"
    )
    env_train = Environment(cfg_torus, seed=42)
    agents_torus = train_qlearning(env_train, episodes=episodes, state_mode="simple", verbose=False)
    
    env_eval = Environment(cfg_torus, seed=999)
    stats_torus = evaluate_greedy(env_eval, agents_torus, episodes=300, state_mode="simple", verbose=False)
    
    print("\n" + "-"*70)
    print("COMPARISON:")
    print(f"Hard Walls: success={stats_walls.success_rate:.3f}, steps={stats_walls.avg_steps_success:.2f}")
    print(f"Torus:      success={stats_torus.success_rate:.3f}, steps={stats_torus.avg_steps_success:.2f}")
    print("-"*70)


def quick_test():
    """Quick sanity test to verify all features work."""
    print("\n" + "="*70)
    print("QUICK SANITY TEST")
    print("="*70)
    
    print("\n1. Testing flee prey...")
    cfg = EnvConfig(width=6, height=6, n_hunters=2, max_steps=50, 
                   prey_policy="flee", reward_mode="cooperative")
    env = Environment(cfg, seed=42)
    obs = env.reset()
    for _ in range(5):
        actions = [0, 1]  # Random actions
        obs, rewards, done, info = env.step(actions)
        if done:
            break
    print("   ✓ Flee prey works!")
    
    print("\n2. Testing selfish rewards...")
    cfg = EnvConfig(width=6, height=6, n_hunters=2, max_steps=50,
                   prey_policy="random", reward_mode="selfish")
    env = Environment(cfg, seed=42)
    obs = env.reset()
    # Force a capture scenario by placing hunter on prey
    env.hunters[0].x, env.hunters[0].y = env.prey.x, env.prey.y
    obs, rewards, done, info = env.step([4, 4])  # STAY actions
    assert done and info["capture"]
    assert rewards[0] == 1.0 and rewards[1] == 0.0
    print("   ✓ Selfish rewards work!")
    
    print("\n3. Testing torus boundaries...")
    cfg = EnvConfig(width=6, height=6, n_hunters=1, max_steps=10, torus=True)
    env = Environment(cfg, seed=42)
    obs = env.reset()
    env.hunters[0].x, env.hunters[0].y = 5, 5
    env.hunters[0].move(1, 6, 6, True)  # Move RIGHT from (5,5)
    assert env.hunters[0].x == 0 and env.hunters[0].y == 5
    print("   ✓ Torus boundaries work!")
    
    print("\n4. Testing enhanced state...")
    from utils.state import state_from_obs
    cfg = EnvConfig(width=8, height=8, n_hunters=2, max_steps=50)
    env = Environment(cfg, seed=42)
    obs = env.reset()
    state_simple = state_from_obs(obs, 0, mode="simple")
    state_enhanced = state_from_obs(obs, 0, mode="enhanced", grid_width=8, grid_height=8)
    assert 0 <= state_simple < 9
    assert 0 <= state_enhanced < 100
    print("   ✓ Enhanced state works!")
    
    print("\n" + "="*70)
    print("✓ All features working correctly!")
    print("="*70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_name = sys.argv[1]
        tests = {
            "quick": quick_test,
            "prey": test_prey_policies,
            "reward": test_reward_modes,
            "state": test_state_representations,
            "grid": test_grid_sizes,
            "hunters": test_hunter_counts,
            "torus": test_torus_vs_walls,
        }
        
        if test_name in tests:
            tests[test_name]()
        else:
            print(f"Unknown test: {test_name}")
            print(f"Available tests: {', '.join(tests.keys())}")
    else:
        print("\nPhase 4 Test Suite")
        print("="*70)
        print("Run specific tests with: python main_phase4.py <test_name>")
        print("\nAvailable tests:")
        print("  quick    - Quick sanity check of all features")
        print("  prey     - Compare random vs flee prey")
        print("  reward   - Compare cooperative vs selfish rewards")
        print("  state    - Compare simple vs enhanced state")
        print("  grid     - Test different grid sizes")
        print("  hunters  - Test different numbers of hunters")
        print("  torus    - Compare torus vs hard walls")
        print("\nRunning quick test by default...\n")
        quick_test()
