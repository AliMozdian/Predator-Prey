# predator_prey_rl/final_evaluation.py
"""
Final Evaluation System (Section 10 - Bonus Points)
Proper implementation with GLOBAL state representation.

IMPORTANT: Global state requires MANY more episodes to train!
- Simple state (9): 3,000-5,000 episodes sufficient
- Enhanced state (100): 10,000-15,000 episodes recommended
- Global state (1,679,616): 50,000-100,000 episodes needed!
"""

import os
import numpy as np
from typing import List, Tuple

from utils.constants import EnvConfig
from env.environment import Environment
from agents.q_agent import QAgent, QConfig
from experiments.train_with_metrics import train_with_metrics, evaluate_with_metrics


# Official evaluation configuration (from documentation Section 10)
EVAL_CONFIG = EnvConfig(
    width=6,
    height=6,
    n_hunters=3,
    max_steps=150,
    torus=True,
    prey_policy="flee",
    reward_mode="cooperative"
)


def calculate_global_state_space():
    """Calculate the size of global state space."""
    # For 6x6 grid with 3 hunters + 1 prey
    # Each position: 36 possibilities (6×6)
    # State: (x_h1, y_h1, x_h2, y_h2, x_h3, y_h3, x_prey, y_prey)
    # Total: 36^4 = 1,679,616 states
    n_positions = EVAL_CONFIG.width * EVAL_CONFIG.height
    n_entities = EVAL_CONFIG.n_hunters + 1  # hunters + prey
    state_space_size = n_positions ** n_entities
    return state_space_size


def explain_state_modes():
    """Print explanation of different state modes."""
    print("\n" + "="*70)
    print("STATE MODE EXPLANATION")
    print("="*70)
    
    print("\n1. SIMPLE STATE (9 states)")
    print("   • Relative position of prey to each hunter")
    print("   • 3×3 grid: NW, N, NE, W, CENTER, E, SW, S, SE")
    print("   • Q-table size: [9, 5] per hunter")
    print("   • Memory: ~180 bytes per hunter")
    print("   • Trains in: 3,000-5,000 episodes")
    print("   • Pros: Fast, reliable")
    print("   • Cons: Limited awareness of teammates")
    
    print("\n2. ENHANCED STATE (100 states)")
    print("   • Combines prey distance/direction + teammate info")
    print("   • Prey: 5 distance bins × 4 directions = 20")
    print("   • Teammate: 5 values (4 directions + none)")
    print("   • Total: 20 × 5 = 100 states")
    print("   • Q-table size: [100, 5] per hunter")
    print("   • Memory: ~2 KB per hunter")
    print("   • Trains in: 10,000-15,000 episodes")
    print("   • Pros: Better coordination")
    print("   • Cons: Still limited global view")
    
    print("\n3. GLOBAL STATE (1,679,616 states)")
    print("   • Complete positions of ALL entities")
    print("   • State: (x_h1, y_h1, x_h2, y_h2, x_h3, y_h3, x_prey, y_prey)")
    print("   • Each position: 0-35 (6×6 grid)")
    print("   • Index = pos_prey + pos_h3*36 + pos_h2*36² + pos_h1*36³")
    print("   • Q-table size: [1679616, 5] per hunter")
    print("   • Memory: ~32 MB per hunter (96 MB total!)")
    print("   • Trains in: 50,000-100,000 episodes")
    print("   • Pros: Perfect information, optimal coordination")
    print("   • Cons: Huge memory, very slow training")
    
    print("\n" + "="*70)
    print("RECOMMENDATION FOR BONUS:")
    print("="*70)
    print("• Use GLOBAL state (as per documentation)")
    print("• Train for 50,000-100,000 episodes")
    print("• Expect ~30-60 minutes training time")
    print("• Q-tables will be ~96 MB total")
    print("• Worth it for maximum bonus points!")
    print("="*70 + "\n")


def train_for_final_evaluation(
    episodes: int = 50000,
    state_mode: str = "global",
    save_dir: str = "results/final_evaluation",
    verbose: bool = True
) -> Tuple[List[QAgent], dict]:
    """
    Train agents for official evaluation with proper state mode.
    
    Args:
        episodes: Number of training episodes (50k-100k for global)
        state_mode: "simple", "enhanced", or "global" (use "global" for bonus!)
        save_dir: Where to save Q-tables
        verbose: Print progress
    
    Returns:
        Tuple of (trained agents, evaluation metrics)
    """
    if verbose:
        print("\n" + "="*70)
        print("FINAL EVALUATION TRAINING (BONUS POINTS)")
        print("="*70)
        print("\nOfficial Configuration (Section 10):")
        print(f"  Grid: {EVAL_CONFIG.width}×{EVAL_CONFIG.height}")
        print(f"  Hunters: {EVAL_CONFIG.n_hunters}")
        print(f"  Prey Policy: {EVAL_CONFIG.prey_policy}")
        print(f"  Boundary: {'Torus' if EVAL_CONFIG.torus else 'Hard Walls'}")
        print(f"  Reward Mode: {EVAL_CONFIG.reward_mode}")
        print(f"  Max Steps: {EVAL_CONFIG.max_steps}")
        print(f"\nTraining Configuration:")
        print(f"  State Mode: {state_mode}")
        print(f"  Episodes: {episodes}")
        
        if state_mode == "global":
            state_space = calculate_global_state_space()
            print(f"  State Space: {state_space:,} states")
            print(f"  Q-table Size: ~{state_space * 5 * 8 / 1024 / 1024:.1f} MB per hunter")
            print(f"  Total Memory: ~{state_space * 5 * 8 * 3 / 1024 / 1024:.1f} MB")
        
        print("="*70)
        
        if state_mode != "global":
            print("\n⚠️  WARNING: Documentation requires GLOBAL state!")
            print("   Using other state modes may reduce bonus points.")
            print("   Recommend: state_mode='global' with 50k-100k episodes\n")
    
    # Create environment
    env = Environment(EVAL_CONFIG, seed=42)
    
    # Adjust Q-config for global state (more exploration needed)
    if state_mode == "global":
        q_config = QConfig(
            epsilon=0.5,           # Higher initial exploration
            epsilon_min=0.01,      # Lower minimum (more final exploration)
            epsilon_decay=0.9995,  # Slower decay
            alpha=0.1,             # Learning rate
            gamma=0.95             # Discount factor
        )
    else:
        q_config = QConfig(epsilon=0.3, epsilon_min=0.05, epsilon_decay=0.999)
    
    # Train
    agents, metrics = train_with_metrics(
        env,
        episodes=episodes,
        state_mode=state_mode,
        q_config=q_config,
        verbose=verbose,
        progress_interval=1000  # Print every 1000 episodes for global
    )
    
    # Evaluate
    if verbose:
        print("\n" + "-"*70)
        print("Evaluating trained agents...")
        print("-"*70)
    
    env_eval = Environment(EVAL_CONFIG, seed=999)
    eval_metrics = evaluate_with_metrics(
        env_eval,
        agents,
        episodes=500,
        state_mode=state_mode,
        verbose=verbose
    )
    
    # Save Q-tables
    os.makedirs(save_dir, exist_ok=True)
    
    # Save individual Q-tables
    for i, agent in enumerate(agents):
        q_path = os.path.join(save_dir, f"hunter_{i}_qtable.npy")
        np.save(q_path, agent.Q)
        if verbose:
            q_size = agent.Q.nbytes / 1024 / 1024
            print(f"Saved Q-table {i}: {q_path} ({q_size:.1f} MB)")
    
    # Save combined qtables.npz (official format)
    combined_path = os.path.join(save_dir, "qtables.npz")
    
    # Add metadata
    metadata = {
        'grid_size': EVAL_CONFIG.width,
        'n_hunters': EVAL_CONFIG.n_hunters,
        'state_mode': state_mode,
        'episodes_trained': episodes,
        'eval_success_rate': eval_metrics['success_rate'],
        'eval_avg_steps': eval_metrics['avg_steps_success'],
    }
    
    np.savez(
        combined_path,
        hunter_0=agents[0].Q,
        hunter_1=agents[1].Q,
        hunter_2=agents[2].Q,
        metadata=metadata
    )
    
    if verbose:
        total_size = os.path.getsize(combined_path) / 1024 / 1024
        print(f"\n✅ Combined Q-tables saved: {combined_path}")
        print(f"   File size: {total_size:.1f} MB")
        print("\n" + "="*70)
        print("FINAL EVALUATION COMPLETE!")
        print("="*70)
        print(f"\nResults:")
        print(f"  State Mode:   {state_mode}")
        print(f"  Episodes:     {episodes}")
        print(f"  Success Rate: {eval_metrics['success_rate']:.3f}")
        print(f"  Avg Steps:    {eval_metrics['avg_steps_success']:.2f}")
        print(f"  Avg Reward:   {eval_metrics['avg_reward']:.2f}")
        print("\n" + "="*70)
        print(f"📦 SUBMIT THIS FILE FOR BONUS: {combined_path}")
        print("="*70 + "\n")
    
    return agents, eval_metrics


def load_and_evaluate_qtables(
    qtables_path: str = "results/final_evaluation/qtables.npz",
    episodes: int = 300,
    verbose: bool = True
) -> dict:
    """
    Load saved Q-tables and evaluate them.
    
    Args:
        qtables_path: Path to qtables.npz file
        episodes: Number of evaluation episodes
        verbose: Print results
    
    Returns:
        Evaluation metrics dictionary
    """
    if verbose:
        print(f"\n{'='*70}")
        print("LOADING AND EVALUATING Q-TABLES")
        print(f"{'='*70}")
        print(f"File: {qtables_path}\n")
    
    # Load
    data = np.load(qtables_path, allow_pickle=True)
    
    # Get metadata
    if 'metadata' in data:
        metadata = data['metadata'].item()
        state_mode = metadata.get('state_mode', 'simple')
        if verbose:
            print("Metadata:")
            for key, value in metadata.items():
                print(f"  {key}: {value}")
            print()
    else:
        state_mode = 'simple'
        if verbose:
            print("No metadata found, assuming simple state mode\n")
    
    # Determine n_states from Q-table shape
    n_states = data['hunter_0'].shape[0]
    
    # Create agents with loaded Q-tables
    agents = []
    for i in range(3):
        agent = QAgent(n_states=n_states, n_actions=5)
        agent.Q = data[f'hunter_{i}']
        agents.append(agent)
        
        if verbose:
            q_size = agent.Q.nbytes / 1024 / 1024
            print(f"Loaded Hunter {i}: {agent.Q.shape} ({q_size:.1f} MB)")
    
    # Evaluate
    if verbose:
        print(f"\nEvaluating for {episodes} episodes...\n")
    
    env = Environment(EVAL_CONFIG, seed=999)
    metrics = evaluate_with_metrics(
        env,
        agents,
        episodes=episodes,
        state_mode=state_mode,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print("EVALUATION COMPLETE")
        print(f"{'='*70}\n")
    
    return metrics


def quick_demo(episodes: int = 5000, state_mode: str = "simple"):
    """
    Quick demo (NOT for bonus - just for testing).
    
    For actual bonus submission:
    - Use state_mode="global"
    - Use episodes=50000 or more
    """
    print("\n" + "="*70)
    print("QUICK DEMO (NOT FOR BONUS SUBMISSION)")
    print("="*70)
    print(f"\nRunning with {state_mode} state, {episodes} episodes")
    print("This is just to test the system!")
    print("\nFor BONUS POINTS, run:")
    print("  train_for_final_evaluation(episodes=50000, state_mode='global')")
    print("="*70)
    
    # Train
    agents, metrics = train_for_final_evaluation(
        episodes=episodes,
        state_mode=state_mode,
        save_dir="results/final_evaluation_demo",
        verbose=True
    )
    
    print("\n✅ Demo complete!")
    print(f"\nQ-tables saved to: results/final_evaluation_demo/qtables.npz")
    print("(This is just a demo - not for submission)")


def train_for_bonus():
    """
    Train properly for bonus submission.
    This uses GLOBAL state with enough episodes.
    WARNING: Takes 30-60 minutes!
    """
    print("\n" + "🏆"*35)
    print("TRAINING FOR BONUS SUBMISSION")
    print("🏆"*35)
    print("\nThis will:")
    print("  • Use GLOBAL state (1.68M states)")
    print("  • Train for 50,000 episodes")
    print("  • Take approximately 30-60 minutes")
    print("  • Create ~96 MB of Q-tables")
    print("\nReady? Press Ctrl+C to cancel, or wait to continue...")
    
    try:
        import time
        time.sleep(5)
    except KeyboardInterrupt:
        print("\n\nCancelled.")
        return
    
    print("\nStarting training...\n")
    
    # Show state mode explanation first
    explain_state_modes()
    
    # Train with global state
    agents, metrics = train_for_final_evaluation(
        episodes=50000,
        state_mode="global",
        save_dir="results/final_evaluation",
        verbose=True
    )
    
    print("\n" + "🏆"*35)
    print("TRAINING COMPLETE - READY FOR SUBMISSION!")
    print("🏆"*35)
    print(f"\n📦 Submit: results/final_evaluation/qtables.npz")
    print(f"   Size: ~96 MB")
    print(f"   Performance: {metrics['success_rate']:.1%} success rate")
    print("\n" + "🏆"*35 + "\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "bonus":
            train_for_bonus()
        elif sys.argv[1] == "explain":
            explain_state_modes()
        elif sys.argv[1] == "demo":
            quick_demo(episodes=5000, state_mode="simple")
        else:
            print("Usage:")
            print("  python final_evaluation.py bonus   - Train for bonus (50k eps, global)")
            print("  python final_evaluation.py explain - Explain state modes")
            print("  python final_evaluation.py demo    - Quick demo (5k eps, simple)")
    else:
        print("\n" + "="*70)
        print("FINAL EVALUATION SYSTEM (Section 10 - Bonus)")
        print("="*70)
        print("\nCommands:")
        print("  python final_evaluation.py bonus   - Train for bonus submission")
        print("  python final_evaluation.py explain - Understand state modes")
        print("  python final_evaluation.py demo    - Quick test")
        print("\nRecommended: Start with 'explain', then run 'bonus'")
        print("="*70 + "\n")
        
        explain_state_modes()
