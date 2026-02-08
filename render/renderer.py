# predator_prey_rl/render/renderer.py
"""
Simple Pygame renderer for watching episodes.
"""

import pygame
import time

class Renderer:
    """Renders the environment using Pygame."""
    
    def __init__(self, width, height, cell_size=60):
        pygame.init()
        self.width = width
        self.height = height
        self.cell_size = cell_size
        
        self.screen = pygame.display.set_mode(
            (width * cell_size, height * cell_size)
        )
        pygame.display.set_caption("Predator-Prey RL")
        
        self.clock = pygame.time.Clock()
        
    def render(self, obs):
        """Render one frame."""
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        
        # Clear screen
        self.screen.fill((255, 255, 255))
        
        # Draw grid
        for x in range(self.width + 1):
            pygame.draw.line(
                self.screen,
                (200, 200, 200),
                (x * self.cell_size, 0),
                (x * self.cell_size, self.height * self.cell_size)
            )
        for y in range(self.height + 1):
            pygame.draw.line(
                self.screen,
                (200, 200, 200),
                (0, y * self.cell_size),
                (self.width * self.cell_size, y * self.cell_size)
            )
        
        # Draw prey (red)
        px, py = obs['prey']
        pygame.draw.circle(
            self.screen,
            (255, 0, 0),
            (int((px + 0.5) * self.cell_size), int((py + 0.5) * self.cell_size)),
            int(self.cell_size * 0.35)
        )
        
        # Draw hunters (blue)
        for i, (hx, hy) in enumerate(obs['hunters']):
            pygame.draw.circle(
                self.screen,
                (0, 0, 255),
                (int((hx + 0.5) * self.cell_size), int((hy + 0.5) * self.cell_size)),
                int(self.cell_size * 0.3)
            )
            
            # Draw hunter number
            font = pygame.font.Font(None, 24)
            text = font.render(str(i), True, (255, 255, 255))
            text_rect = text.get_rect(
                center=(int((hx + 0.5) * self.cell_size), int((hy + 0.5) * self.cell_size))
            )
            self.screen.blit(text, text_rect)
        
        pygame.display.flip()
        self.clock.tick(2)  # 2 FPS
    
    def close(self):
        """Close the renderer."""
        pygame.quit()
