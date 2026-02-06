# predator_prey_rl/visualization/animations.py
"""
Create animations of episodes for visualization and debugging.
"""

from __future__ import annotations
import os
from typing import List, Optional, Tuple, Dict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.colors as mcolors


def create_episode_animation(
    episode_data: List[Dict],
    grid_size: Tuple[int, int],
    save_path: str,
    fps: int = 2,
    title: Optional[str] = None
):
    """
    Create animated GIF of an episode.
    
    Args:
        episode_data: List of step dictionaries with 'hunters' and 'prey' positions
        grid_size: (width, height)
        save_path: Where to save the GIF
        fps: Frames per second
        title: Animation title
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def init():
        ax.clear()
        ax.set_xlim(-0.5, grid_size[0] - 0.5)
        ax.set_ylim(-0.5, grid_size[1] - 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(grid_size[0]))
        ax.set_yticks(range(grid_size[1]))
        if title:
            ax.set_title(title)
        return []
    
    def update(frame):
        ax.clear()
        ax.set_xlim(-0.5, grid_size[0] - 0.5)
        ax.set_ylim(-0.5, grid_size[1] - 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(range(grid_size[0]))
        ax.set_yticks(range(grid_size[1]))
        
        # Draw grid cells
        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                rect = patches.Rectangle((i-0.5, j-0.5), 1, 1, 
                                        linewidth=1, edgecolor='gray', 
                                        facecolor='white', alpha=0.3)
                ax.add_patch(rect)
        
        step_data = episode_data[frame]
        
        # Draw prey
        px, py = step_data['prey']
        prey_circle = patches.Circle((px, py), 0.3, color='red', 
                                     ec='darkred', linewidth=2, zorder=10)
        ax.add_patch(prey_circle)
        ax.text(px, py, '🎯', ha='center', va='center', fontsize=20, zorder=11)
        
        # Draw hunters
        for i, (hx, hy) in enumerate(step_data['hunters']):
            hunter_circle = patches.Circle((hx, hy), 0.25, color='blue', 
                                          ec='darkblue', linewidth=2, alpha=0.7, zorder=10)
            ax.add_patch(hunter_circle)
            ax.text(hx, hy, str(i+1), ha='center', va='center', 
                   fontsize=12, color='white', weight='bold', zorder=11)
        
        # Title with step number
        step_title = f"Step {frame + 1}/{len(episode_data)}"
        if title:
            step_title = f"{title} - {step_title}"
        ax.set_title(step_title)
        
        # Legend
        prey_patch = mpatches.Patch(color='red', label='Prey')
        hunter_patch = mpatches.Patch(color='blue', label='Hunters')
        ax.legend(handles=[hunter_patch, prey_patch], loc='upper right')
        
        return []
    
    # Create animation
    anim = FuncAnimation(fig, update, init_func=init,
                        frames=len(episode_data), interval=1000/fps,
                        blit=True, repeat=True)
    
    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    writer = PillowWriter(fps=fps)
    anim.save(save_path, writer=writer)
    plt.close()
    
    print(f"Animation saved: {save_path}")


def create_static_grid_visualization(
    hunters: List[Tuple[int, int]],
    prey: Tuple[int, int],
    grid_size: Tuple[int, int],
    save_path: Optional[str] = None,
    title: str = "Grid State",
    show: bool = True
):
    """
    Create a static visualization of a single grid state.
    
    Args:
        hunters: List of (x, y) positions
        prey: (x, y) position
        grid_size: (width, height)
        save_path: Path to save image
        title: Figure title
        show: Whether to display
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.set_xlim(-0.5, grid_size[0] - 0.5)
    ax.set_ylim(-0.5, grid_size[1] - 0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(grid_size[0]))
    ax.set_yticks(range(grid_size[1]))
    
    # Draw grid cells
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            rect = patches.Rectangle((i-0.5, j-0.5), 1, 1, 
                                    linewidth=1, edgecolor='gray', 
                                    facecolor='white', alpha=0.3)
            ax.add_patch(rect)
    
    # Draw prey
    px, py = prey
    prey_circle = patches.Circle((px, py), 0.3, color='red', 
                                 ec='darkred', linewidth=2, zorder=10)
    ax.add_patch(prey_circle)
    ax.text(px, py, '🎯', ha='center', va='center', fontsize=24, zorder=11)
    
    # Draw hunters
    for i, (hx, hy) in enumerate(hunters):
        hunter_circle = patches.Circle((hx, hy), 0.25, color='blue', 
                                      ec='darkblue', linewidth=2, alpha=0.7, zorder=10)
        ax.add_patch(hunter_circle)
        ax.text(hx, hy, str(i+1), ha='center', va='center', 
               fontsize=14, color='white', weight='bold', zorder=11)
    
    ax.set_title(title, fontsize=14, weight='bold')
    
    # Legend
    prey_patch = mpatches.Patch(color='red', label='Prey')
    hunter_patch = mpatches.Patch(color='blue', label='Hunters')
    ax.legend(handles=[hunter_patch, prey_patch], loc='upper right', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
