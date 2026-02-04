# predator_prey_rl/utils/state.py
"""
State representation utilities for Q-learning agents.
Provides multiple state encoding schemes to keep Q-table manageable.
"""

from typing import Tuple, List


def sign_bin(v: int) -> int:
    """Maps any int to {-1,0,1}."""
    if v < 0:
        return -1
    if v > 0:
        return 1
    return 0


def state_from_obs_simple(obs, hunter_index: int) -> int:
    """
    SIMPLE state (9 states): Only relative position to prey.
    dx_bin in {-1,0,1}, dy_bin in {-1,0,1}
    Encode to an integer in [0..8].
    
    This is the original Phase 3 implementation.
    Good for: Quick testing, small grids, simple scenarios.
    """
    hx, hy = obs["hunters"][hunter_index]
    px, py = obs["prey"]

    dx = px - hx
    dy = py - hy

    dxb = sign_bin(dx)  # -1,0,1
    dyb = sign_bin(dy)

    # Map (-1,0,1) -> (0,1,2)
    dx_i = dxb + 1
    dy_i = dyb + 1

    # index in [0..8]
    return dy_i * 3 + dx_i


def quantize_distance(d: int, bins: List[int]) -> int:
    """
    Quantize a distance into discrete bins.
    bins = [b1, b2, b3] creates ranges: [0,b1), [b1,b2), [b2,b3), [b3,inf)
    Returns bin index.
    """
    for i, threshold in enumerate(bins):
        if d < threshold:
            return i
    return len(bins)


def state_from_obs_enhanced(obs, hunter_index: int, grid_width: int, grid_height: int) -> int:
    """
    ENHANCED state: Includes teammate information.
    
    State components:
    1. Relative position to prey (quantized into 5 distance bins × 4 directions = 20 states)
    2. Nearest teammate info (4 directions or "none" = 5 states)
    
    Total state space: 20 × 5 = 100 states
    
    This is more informative than the simple 9-state version while still being manageable.
    """
    hx, hy = obs["hunters"][hunter_index]
    px, py = obs["prey"]
    
    # 1. Relative position to prey (quantized)
    dx = px - hx
    dy = py - hy
    
    # Calculate Manhattan distance
    dist_to_prey = abs(dx) + abs(dy)
    
    # Quantize distance into bins: [0-1, 2-3, 4-5, 6-8, 9+]
    dist_bin = quantize_distance(dist_to_prey, [2, 4, 6, 9])  # 5 bins total
    
    # Determine primary direction to prey (4 directions)
    if abs(dx) > abs(dy):
        direction = 0 if dx > 0 else 2  # RIGHT or LEFT
    else:
        direction = 1 if dy > 0 else 3  # DOWN or UP
    
    prey_state = dist_bin * 4 + direction  # 0..19
    
    # 2. Nearest teammate information
    min_teammate_dist = float('inf')
    nearest_teammate_dir = 4  # Default: no teammate info (index 4)
    
    for i, (tx, ty) in enumerate(obs["hunters"]):
        if i == hunter_index:
            continue
        
        tdx = tx - hx
        tdy = ty - hy
        teammate_dist = abs(tdx) + abs(tdy)
        
        if teammate_dist < min_teammate_dist:
            min_teammate_dist = teammate_dist
            # Determine direction to nearest teammate
            if abs(tdx) > abs(tdy):
                nearest_teammate_dir = 0 if tdx > 0 else 2  # RIGHT or LEFT
            else:
                nearest_teammate_dir = 1 if tdy > 0 else 3  # DOWN or UP
    
    # If no nearby teammate (or only 1 hunter), use index 4
    if min_teammate_dist > (grid_width + grid_height) // 2:
        nearest_teammate_dir = 4
    
    teammate_state = nearest_teammate_dir  # 0..4
    
    # Combine: 20 × 5 = 100 total states
    return prey_state * 5 + teammate_state


def state_from_obs_global(obs, hunter_index: int, grid_width: int, grid_height: int) -> int:
    """
    GLOBAL state: Full position encoding (for final evaluation).
    
    This encodes the complete state: (x_h1, y_h1, x_h2, y_h2, x_h3, y_h3, x_prey, y_prey)
    Following the exact formula from the documentation:
    
    pos = x + grid_width * y
    index = pos_prey + pos_h3 * (grid_width * grid_height) + 
            pos_h2 * (grid_width * grid_height)^2 + 
            pos_h1 * (grid_width * grid_height)^3
    
    WARNING: This creates a HUGE state space!
    For 6×6 grid with 3 hunters: 36^4 = 1,679,616 states
    Only use this for the final evaluation scenario with sufficient training.
    """
    grid_size = grid_width * grid_height
    
    # Get positions
    hunters_pos = obs["hunters"]
    prey_pos = obs["prey"]
    
    # Convert (x, y) to linear position
    def pos_to_index(x: int, y: int) -> int:
        return x + grid_width * y
    
    pos_prey = pos_to_index(prey_pos[0], prey_pos[1])
    
    # Build index according to documentation formula
    # Assumes hunters are indexed 0, 1, 2, ... in order
    index = pos_prey
    
    for i in range(len(hunters_pos)):
        hx, hy = hunters_pos[i]
        pos_h = pos_to_index(hx, hy)
        index += pos_h * (grid_size ** (i + 1))
    
    return index


# Default state function (can be switched easily)
def state_from_obs(obs, hunter_index: int, mode: str = "simple", 
                   grid_width: int = 8, grid_height: int = 8) -> int:
    """
    Unified state function with multiple modes.
    
    Modes:
    - "simple": 9 states (default, fast, good for testing)
    - "enhanced": 100 states (better for multi-agent cooperation)
    - "global": Full state space (only for final evaluation)
    """
    if mode == "simple":
        return state_from_obs_simple(obs, hunter_index)
    elif mode == "enhanced":
        return state_from_obs_enhanced(obs, hunter_index, grid_width, grid_height)
    elif mode == "global":
        return state_from_obs_global(obs, hunter_index, grid_width, grid_height)
    else:
        raise ValueError(f"Unknown state mode: {mode}")


def get_state_space_size(mode: str, grid_width: int = 8, grid_height: int = 8, 
                         n_hunters: int = 2) -> int:
    """
    Calculate the size of the state space for a given mode.
    """
    if mode == "simple":
        return 9
    elif mode == "enhanced":
        return 100
    elif mode == "global":
        grid_size = grid_width * grid_height
        return grid_size ** (n_hunters + 1)  # All hunters + prey
    else:
        raise ValueError(f"Unknown state mode: {mode}")
