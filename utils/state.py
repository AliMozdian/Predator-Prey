# predator_prey_rl/utils/state.py

def sign_bin(v: int) -> int:
    """Maps any int to {-1,0,1}."""
    if v < 0:
        return -1
    if v > 0:
        return 1
    return 0

def state_from_obs(obs, hunter_index: int) -> int:
    """
    Minimal local state:
      dx_bin in {-1,0,1}, dy_bin in {-1,0,1}
    Encode to an integer in [0..8].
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
