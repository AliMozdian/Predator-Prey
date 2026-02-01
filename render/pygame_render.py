# Visualization only (not used during training)
# predator_prey_rl/render/pygame_render.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List, Optional

import pygame


@dataclass
class RenderConfig:
    cell_size: int = 70
    margin: int = 2
    fps: int = 10

    # Colors (simple & readable)
    bg_color: Tuple[int, int, int] = (20, 20, 20)
    grid_color: Tuple[int, int, int] = (50, 50, 50)
    hunter_color: Tuple[int, int, int] = (220, 60, 60)
    prey_color: Tuple[int, int, int] = (60, 220, 60)
    text_color: Tuple[int, int, int] = (230, 230, 230)


class PygameRenderer:
    def __init__(self, width: int, height: int, title: str = "Predator–Prey", cfg: RenderConfig | None = None):
        self.width = width
        self.height = height
        self.cfg = cfg or RenderConfig()

        pygame.init()
        pygame.display.set_caption(title)

        w_px = self.width * self.cfg.cell_size
        h_px = self.height * self.cfg.cell_size + 60  # bottom bar for text
        self.screen = pygame.display.set_mode((w_px, h_px))

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 20)

    def close(self) -> None:
        pygame.quit()

    def handle_events(self) -> bool:
        """
        Returns False if user wants to quit.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def draw(
        self,
        hunters: List[Tuple[int, int]],
        prey: Tuple[int, int],
        step: int,
        info_text: str = "",
    ) -> None:
        self.screen.fill(self.cfg.bg_color)

        # Draw grid
        for y in range(self.height):
            for x in range(self.width):
                rect = pygame.Rect(
                    x * self.cfg.cell_size + self.cfg.margin,
                    y * self.cfg.cell_size + self.cfg.margin,
                    self.cfg.cell_size - 2 * self.cfg.margin,
                    self.cfg.cell_size - 2 * self.cfg.margin,
                )
                pygame.draw.rect(self.screen, self.cfg.grid_color, rect, width=1)

        # Draw prey (circle)
        px, py = prey
        prey_center = (
            px * self.cfg.cell_size + self.cfg.cell_size // 2,
            py * self.cfg.cell_size + self.cfg.cell_size // 2,
        )
        pygame.draw.circle(self.screen, self.cfg.prey_color, prey_center, self.cfg.cell_size // 3)

        # Draw hunters (squares with id label)
        for i, (hx, hy) in enumerate(hunters):
            rect = pygame.Rect(
                hx * self.cfg.cell_size + self.cfg.cell_size * 0.2,
                hy * self.cfg.cell_size + self.cfg.cell_size * 0.2,
                self.cfg.cell_size * 0.6,
                self.cfg.cell_size * 0.6,
            )
            pygame.draw.rect(self.screen, self.cfg.hunter_color, rect)

            label = self.font.render(str(i + 1), True, self.cfg.text_color)
            label_rect = label.get_rect(center=(rect.centerx, rect.centery))
            self.screen.blit(label, label_rect)

        # Bottom info bar
        bar_y = self.height * self.cfg.cell_size
        pygame.draw.rect(self.screen, (10, 10, 10), pygame.Rect(0, bar_y, self.width * self.cfg.cell_size, 60))

        txt = f"Step: {step}    {info_text}"
        text_surface = self.font.render(txt, True, self.cfg.text_color)
        self.screen.blit(text_surface, (10, bar_y + 18))

        pygame.display.flip()
        self.clock.tick(self.cfg.fps)
