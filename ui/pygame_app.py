# ui/pygame_app.py

from __future__ import annotations
import math
import random
from typing import Callable, Dict, Optional, Tuple, List

import pygame
from pygame import gfxdraw

from engine import State, X, O, EMPTY, initial_state, legal_moves, apply_move, winner
from agents.random_agent import RandomAgent
from agents.exhaustive_agent import ExhaustiveAgent
from agents.minimax_agent import MinimaxAgent

from agents.value_iteration_agent import ValueIterationAgent
from agents.policy_iteration_agent import PolicyIterationAgent
from agents.mpi_agent import ModifiedPolicyIterationAgent
from agents.gpi_agent import GeneralizedPolicyIterationAgent

from agents.monte_carlo_agent import MonteCarloAgent
from agents.sarsa_agent import SARSAAgent
from agents.expected_sarsa_agent import ExpectedSARSAAgent
from agents.q_learning_agent import QLearningAgent
from agents.double_q_learning_agent import DoubleQLearningAgent


# ==================== DISPLAY / THEME ====================
# Logical (design) size
W, H = 520, 660
# Supersampling: render to a hi-res canvas and downscale (crisp AA)
SCALE = 2

BOARD_SIZE = 480
MARGIN = (W - BOARD_SIZE) // 2
CELL = BOARD_SIZE // 3
FPS = 60

# Colors
BG_COLOR = (14, 16, 22)  # dark backdrop
VIGNETTE = (0, 180, 255)  # cyan glow
GRID_COLOR = (70, 90, 160)  # grid
GRID_HILITE = (210, 230, 255)  # thin AA overlay
X_COLOR = (255, 110, 135)  # coral pink
O_COLOR = (130, 215, 255)  # light cyan
TEXT_COLOR = (255, 255, 255)  # near-white for readability
SUBDUED = (195, 205, 220)  # secondary text
WIN_COLOR = (255, 225, 140)  # golden line/particles

# Fonts (try nice families, fall back to system)
FONT_PREFS = [
    "SF Pro Display",
    "Avenir Next",
    "Helvetica Neue",
    "Helvetica",
    "Arial",
    "DejaVu Sans",
    None,
]

# Dropdown content (label, selectable?)
AGENT_MENU = [
    ("Human", True),
    ("Random", True),
    ("Exhaustive", True),
    ("Minimax", True),
    ("VI", True),
    ("PI", True),
    ("MPI", True),
    ("GPI", True),
    ("MC", True),
    ("SARSA", True),
    ("ExpSARSA", True),
    ("Q-Learning", True),
    ("DoubleQ", True),
]
ITEM_H = 36
MAX_VISIBLE = 7  # show 7 items and scroll if more

# ==================== AGENTS REGISTRY ====================
AGENT_FACTORIES: Dict[str, Callable[[], object]] = {
    "Human": lambda: None,
    "Random": lambda: RandomAgent(),
    "Exhaustive": lambda: ExhaustiveAgent(),
    "Minimax": lambda: MinimaxAgent(),
    "VI": lambda: ValueIterationAgent(),
    "PI": lambda: PolicyIterationAgent(),
    "MPI": lambda: ModifiedPolicyIterationAgent(),
    "GPI": lambda: GeneralizedPolicyIterationAgent(),
    "MC": lambda: MonteCarloAgent(),
    "SARSA": lambda: SARSAAgent(),
    "ExpSARSA": lambda: ExpectedSARSAAgent(),
    "Q-Learning": lambda: QLearningAgent(),
    "DoubleQ": lambda: DoubleQLearningAgent(),
}


# ==================== HELPERS ====================
def s(v: int | float) -> int:
    """Scale a logical value to supersampled pixels."""
    return int(round(v * SCALE))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def cell_center(idx: int) -> Tuple[int, int]:
    r, c = divmod(idx, 3)
    x = MARGIN + c * CELL + CELL // 2
    y = MARGIN + r * CELL + CELL // 2
    return x, y


def within_board(px, py) -> bool:
    return MARGIN <= px < MARGIN + BOARD_SIZE and MARGIN <= py < MARGIN + BOARD_SIZE


def pos_to_cell(px, py) -> Optional[int]:
    if not within_board(px, py):
        return None
    c = (px - MARGIN) // CELL
    r = (py - MARGIN) // CELL
    return int(r * 3 + c)


def draw_glow_circle(surf, x, y, r, color, layers=8):
    """
    Soft radial glow compatible with all Pygame builds.
    Draws RGBA circles on a temporary alpha surface, then blits.
    """
    size = int(s((r * 2) + 4))
    glow = pygame.Surface((size, size), pygame.SRCALPHA)
    cx = cy = size // 2

    # Alpha ramps up toward the center but never exceeds 255
    for i in range(layers, 0, -1):
        alpha = int(220 * (i / layers))  # <= 220
        rad = int(s(r * i / layers))
        pygame.draw.circle(glow, (*color, alpha), (cx, cy), rad)

    surf.blit(glow, (s(x) - cx, s(y) - cy))


def draw_aa_line(surf, color, a, b, width):
    """Thick AA line (solid + aaline)."""
    ax, ay = a
    bx, by = b
    pygame.draw.line(surf, color, (s(ax), s(ay)), (s(bx), s(by)), max(1, s(width)))
    pygame.draw.aaline(surf, color, (s(ax), s(ay)), (s(bx), s(by)))


# ==================== PARTICLES (WIN EFFECT) ====================
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "radius")

    def __init__(self, x, y, color):
        ang = random.random() * 2 * math.pi
        spd = random.uniform(120, 240)  # px/sec
        self.vx = math.cos(ang) * spd
        self.vy = math.sin(ang) * spd
        self.x, self.y = x, y
        self.max_life = random.uniform(0.6, 1.0)
        self.life = self.max_life
        self.color = color
        self.radius = random.uniform(3.0, 5.0)

    def update(self, dt):
        self.life = max(0.0, self.life - dt)
        # friction + light gravity
        self.vx *= 1.0 - 0.9 * dt
        self.vy = self.vy * (1.0 - 0.9 * dt) + 240 * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def draw(self, surf):
        if self.life <= 0:
            return
        alpha = int(255 * (self.life / self.max_life))
        pygame.draw.circle(
            surf, (*self.color, alpha), (s(self.x), s(self.y)), s(self.radius)
        )


# ==================== MAIN UI ====================
class NeonTicTacToe:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Tic-Tac-Toe — Neon UI")
        # Window at logical size
        self.window = pygame.display.set_mode((W, H), pygame.SRCALPHA)
        # Supersampled canvas
        self.canvas = pygame.Surface((s(W), s(H)), pygame.SRCALPHA)
        self.clock = pygame.time.Clock()

        # Fonts (scaled for SSAA) — slightly larger + bold for clarity
        self.font_big = pygame.font.SysFont(self._pick_font(), s(36), bold=True)
        self.font_med = pygame.font.SysFont(self._pick_font(), s(24), bold=True)
        self.font_small = pygame.font.SysFont(self._pick_font(), s(18))

        # Game state
        self.state: State = initial_state()
        self.current_player: int = X
        self.x_agent_name = "Human"
        self.o_agent_name = "Minimax"
        self.x_agent = None
        self.o_agent = MinimaxAgent()

        # UI state
        self.status_text = "New game. X to move."
        self.hover_idx: Optional[int] = None
        self.last_click_idx: Optional[int] = None
        self.pulse_timer: float = 0.0
        self.win_line_anim: float = 0.0
        self.particles: List[Particle] = []
        self.screen_flash: float = 0.0  # 0..1

        # HUD / dropdown
        self.hud_rect = pygame.Rect(0, BOARD_SIZE + 10, W, H - (BOARD_SIZE + 10))
        self.dropdown_open = None
        self._boxes = {}
        self._dropdown_rect = None
        self.drop_scroll = 0  # scroll offset for dropdown

        self.need_ai_tick = True

    # ---------- fonts ----------
    def _pick_font(self):
        for name in FONT_PREFS:
            try:
                pygame.font.SysFont(name, 12)
                return name
            except Exception:
                continue
        return None

    # ---------- agents ----------
    def make_agent(self, name: str):
        return AGENT_FACTORIES[name]()

    def set_agents(self, x_name: str, o_name: str):
        self.x_agent_name, self.o_agent_name = x_name, o_name
        self.x_agent = self.make_agent(x_name)
        self.o_agent = self.make_agent(o_name)

    # ---------- game flow ----------
    def new_game(self):
        self.state = initial_state()
        self.current_player = X
        self.status_text = "New game. X to move."
        self.hover_idx = None
        self.last_click_idx = None
        self.win_line_anim = 0.0
        self.particles.clear()
        self.screen_flash = 0.0
        self.need_ai_tick = True

    def apply_and_step(self, move: int):
        self.state = apply_move(self.state, move, self.current_player)
        self.last_click_idx = move
        self.pulse_timer = 0.0
        self.current_player = -self.current_player
        w = winner(self.state)
        if w is not None:
            if w == 0:
                self.status_text = "Draw!"
            else:
                self.status_text = ("X" if w == X else "O") + " wins!"
            self.win_line_anim = 0.0001
            self._spawn_win_particles()
            self.screen_flash = 0.6
        else:
            self.status_text = ("X" if self.current_player == X else "O") + " to move."

    def ai_move_if_needed(self):
        if winner(self.state) is not None:
            return
        agent = self.x_agent if self.current_player == X else self.o_agent
        if agent is None:
            return
        move = agent.select_move(self.state, self.current_player)
        self.apply_and_step(move)

    def _spawn_win_particles(self):
        trip = self._winning_triplet()
        if not trip:
            return
        for idx in trip:
            cx, cy = cell_center(idx)
            for _ in range(45):  # particles per winning cell
                self.particles.append(Particle(cx, cy, WIN_COLOR))

    # ---------- rendering ----------
    def draw(self, dt: float):
        c = self.canvas
        c.fill(BG_COLOR)

        # vignette glow
        draw_glow_circle(c, W // 2, BOARD_SIZE // 2 + 40, 380, VIGNETTE, layers=12)

        # board panel
        panel = pygame.Surface(
            (s(BOARD_SIZE + 24), s(BOARD_SIZE + 24)), pygame.SRCALPHA
        )
        pygame.draw.rect(
            panel, (255, 255, 255, 18), panel.get_rect(), border_radius=s(22)
        )
        c.blit(panel, (s(MARGIN - 12), s(MARGIN - 12)))

        # grid
        for i in range(1, 3):
            x = MARGIN + i * CELL
            pygame.draw.line(
                c, GRID_COLOR, (s(x), s(MARGIN)), (s(x), s(MARGIN + BOARD_SIZE)), s(3)
            )
            pygame.draw.aaline(
                c, GRID_HILITE, (s(x), s(MARGIN)), (s(x), s(MARGIN + BOARD_SIZE))
            )
            y = MARGIN + i * CELL
            pygame.draw.line(
                c, GRID_COLOR, (s(MARGIN), s(y)), (s(MARGIN + BOARD_SIZE), s(y)), s(3)
            )
            pygame.draw.aaline(
                c, GRID_HILITE, (s(MARGIN), s(y)), (s(MARGIN + BOARD_SIZE), s(y))
            )

        # hover glow
        if self.hover_idx is not None and winner(self.state) is None:
            hx, hy = cell_center(self.hover_idx)
            draw_glow_circle(c, hx, hy, 48, (0, 200, 255), layers=6)

        # marks
        for idx, val in enumerate(self.state):
            if val == EMPTY:
                continue
            cx, cy = cell_center(idx)
            # pulse on latest placed mark
            scale = 1.0
            if self.last_click_idx == idx and self.pulse_timer < 0.22:
                scale = lerp(0.7, 1.0, min(self.pulse_timer / 0.22, 1.0))
            if val == X:
                self._draw_X(c, cx, cy, 40 * scale, X_COLOR)
            else:
                self._draw_O(c, cx, cy, 36 * scale, O_COLOR)
        self.pulse_timer += dt

        # win line
        self._draw_win_line(c, dt)

        # particles
        self._update_particles(dt)
        for p in self.particles:
            p.draw(c)

        # HUD
        self._draw_hud(c)

        # screen flash on win
        if self.screen_flash > 0:
            alpha = int(255 * min(1.0, self.screen_flash))
            overlay = pygame.Surface((s(W), s(H)), pygame.SRCALPHA)
            overlay.fill((255, 255, 255, alpha // 4))
            c.blit(overlay, (0, 0))
            self.screen_flash = max(0.0, self.screen_flash - dt * 0.9)

        # downscale to window (SSAA)
        pygame.transform.smoothscale(c, (W, H), self.window)

    def _draw_X(self, surf, cx, cy, r, color):
        # two diagonal lines with glow
        draw_glow_circle(surf, cx, cy, r + 18, color, layers=4)
        dx = r * 0.72
        dy = r * 0.72
        draw_aa_line(surf, color, (cx - dx, cy - dy), (cx + dx, cy + dy), 6)
        draw_aa_line(surf, color, (cx - dx, cy + dy), (cx + dx, cy - dy), 6)

    def _draw_O(self, surf, cx, cy, r_outer, color):
        draw_glow_circle(surf, cx, cy, r_outer + 18, color, layers=4)
        r_inner = max(1.0, r_outer - 10)
        # crisp ring via filled outer then cut inner with BG color
        gfxdraw.aacircle(surf, s(cx), s(cy), s(r_outer), color)
        gfxdraw.filled_circle(surf, s(cx), s(cy), s(r_outer), color)
        gfxdraw.filled_circle(surf, s(cx), s(cy), s(r_inner), BG_COLOR)
        gfxdraw.aacircle(surf, s(cx), s(cy), s(r_inner), BG_COLOR)

    def _winning_triplet(self) -> Optional[Tuple[int, int, int]]:
        lines = [
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6),
        ]
        for a, b, c in lines:
            ssum = self.state[a] + self.state[b] + self.state[c]
            if abs(ssum) == 3:
                return (a, b, c)
        return None

    def _draw_win_line(self, surf, dt: float):
        if self.win_line_anim <= 0.0:
            return
        trip = self._winning_triplet()
        if not trip:
            return
        a, b, c = trip
        x1, y1 = cell_center(a)
        x3, y3 = cell_center(c)
        t = min(1.0, self.win_line_anim)
        xm = lerp(x1, x3, t)
        ym = lerp(y1, y3, t)
        draw_aa_line(surf, WIN_COLOR, (x1, y1), (xm, ym), 8)
        self.win_line_anim = min(1.0, self.win_line_anim + dt * 1.6)

    def _update_particles(self, dt: float):
        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.life > 0]

    def _shadow_text(self, text_surf, pos):
        # stronger two-pass shadow for readability on bright glow
        ox, oy = pos
        for dx, dy, alpha in ((3, 3, 120), (1, 1, 90)):
            shadow = pygame.Surface(text_surf.get_size(), pygame.SRCALPHA)
            shadow.blit(text_surf, (0, 0))
            shadow.fill((0, 0, 0, alpha), special_flags=pygame.BLEND_RGBA_MULT)
            self.canvas.blit(shadow, (ox + s(dx), oy + s(dy)))
        self.canvas.blit(text_surf, (ox, oy))

    def _draw_hud(self, surf):
        # translucent panel
        hud = pygame.Surface((s(self.hud_rect.w), s(self.hud_rect.h)), pygame.SRCALPHA)
        pygame.draw.rect(hud, (255, 255, 255, 18), hud.get_rect(), border_radius=s(18))
        surf.blit(hud, (s(self.hud_rect.left), s(self.hud_rect.top)))

        left = s(24)
        top = s(self.hud_rect.top + 12)
        title = self.font_med.render("Players", True, TEXT_COLOR)
        self._shadow_text(title, (left, top))

        # selection boxes (slightly wider/taller)
        x_box = pygame.Rect(24, self.hud_rect.top + 36, 190, 38)
        o_box = pygame.Rect(24 + 200, self.hud_rect.top + 36, 190, 38)
        n_box = pygame.Rect(W - 150, self.hud_rect.top + 36, 120, 38)
        self._boxes = {"x": x_box, "o": o_box, "new": n_box}

        self._draw_select_box(surf, x_box, f"X: {self.x_agent_name}")
        self._draw_select_box(surf, o_box, f"O: {self.o_agent_name}")
        self._draw_button(surf, n_box, "New Game")

        status = self.font_small.render(self.status_text, True, SUBDUED)
        self._shadow_text(status, (s(24), s(self.hud_rect.top + 86)))

        # dropdown menu (with scrolling, section separator, auto open direction)
        if self.dropdown_open in ("x", "o"):
            items = AGENT_MENU[:]  # list[(label, selectable)]
            box = self._boxes[self.dropdown_open]

            total_h = ITEM_H * min(MAX_VISIBLE, len(items))
            open_down = (box.bottom + 4 + total_h) <= H
            menu_top = (box.bottom + 4) if open_down else (box.top - 4 - total_h)
            menu_rect = pygame.Rect(box.left, menu_top, box.width, total_h)

            # clamp scroll
            max_scroll = max(0, len(items) - MAX_VISIBLE)
            self.drop_scroll = max(0, min(self.drop_scroll, max_scroll))

            pygame.draw.rect(
                surf,
                (30, 34, 48),
                (s(menu_rect.left), s(menu_rect.top), s(menu_rect.w), s(menu_rect.h)),
                border_radius=s(12),
            )
            pygame.draw.rect(
                surf,
                (255, 255, 255, 30),
                (s(menu_rect.left), s(menu_rect.top), s(menu_rect.w), s(menu_rect.h)),
                width=s(1),
                border_radius=s(12),
            )

            # visible slice
            start = self.drop_scroll
            end = min(len(items), start + MAX_VISIBLE)
            y = menu_rect.top
            for i in range(start, end):
                label, selectable = items[i]
                item_rect = pygame.Rect(menu_rect.left, y, menu_rect.width, ITEM_H)

                if not selectable:
                    txt = self.font_small.render(label, True, (200, 210, 225))
                    self._shadow_text(
                        txt, (s(item_rect.left + 12), s(item_rect.top + 8))
                    )
                else:
                    txt = self.font_small.render(label, True, TEXT_COLOR)
                    self._shadow_text(
                        txt, (s(item_rect.left + 12), s(item_rect.top + 8))
                    )

                # separator line
                pygame.draw.line(
                    surf,
                    (255, 255, 255, 28),
                    (s(item_rect.left + 8), s(item_rect.bottom)),
                    (s(item_rect.right - 8), s(item_rect.bottom)),
                    s(1),
                )
                y += ITEM_H

            # tiny scroll indicators if needed
            if self.drop_scroll > 0:
                pygame.draw.polygon(
                    surf,
                    (220, 230, 255),
                    [
                        (s(menu_rect.centerx), s(menu_rect.top + 6)),
                        (s(menu_rect.centerx - 6), s(menu_rect.top + 14)),
                        (s(menu_rect.centerx + 6), s(menu_rect.top + 14)),
                    ],
                )
            if self.drop_scroll < max_scroll:
                pygame.draw.polygon(
                    surf,
                    (220, 230, 255),
                    [
                        (s(menu_rect.centerx), s(menu_rect.bottom - 6)),
                        (s(menu_rect.centerx - 6), s(menu_rect.bottom - 14)),
                        (s(menu_rect.centerx + 6), s(menu_rect.bottom - 14)),
                    ],
                )

            # store for input hit testing
            self._dropdown_rect = (menu_rect, items, start, end)
        else:
            self._dropdown_rect = None

    def _draw_select_box(self, surf, rect: pygame.Rect, text: str):
        pygame.draw.rect(
            surf,
            (255, 255, 255, 26),
            (s(rect.left), s(rect.top), s(rect.w), s(rect.h)),
            border_radius=s(10),
        )
        pygame.draw.rect(
            surf,
            (255, 255, 255, 50),
            (s(rect.left), s(rect.top), s(rect.w), s(rect.h)),
            width=s(1),
            border_radius=s(10),
        )
        label = self.font_small.render(text, True, TEXT_COLOR)
        self._shadow_text(label, (s(rect.left + 10), s(rect.top + 9)))

    def _draw_button(self, surf, rect: pygame.Rect, text: str):
        pygame.draw.rect(
            surf,
            (0, 140, 255, 70),
            (s(rect.left), s(rect.top), s(rect.w), s(rect.h)),
            border_radius=s(10),
        )
        pygame.draw.rect(
            surf,
            (140, 210, 255, 140),
            (s(rect.left), s(rect.top), s(rect.w), s(rect.h)),
            width=s(1),
            border_radius=s(10),
        )
        label = self.font_small.render(text, True, (240, 248, 255))
        self._shadow_text(label, (s(rect.left + 14), s(rect.top + 9)))

    # ---------- loop & input ----------
    def run(self):
        self.new_game()
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            running = self.handle_events()
            # hover index from mouse (window coords are already logical)
            mx, my = pygame.mouse.get_pos()
            self.hover_idx = pos_to_cell(mx, my)

            self.draw(dt)
            pygame.display.flip()

            if self.need_ai_tick:
                self.need_ai_tick = False
                self.ai_move_if_needed()
        pygame.quit()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n:
                    self.new_game()
                elif event.key == pygame.K_ESCAPE:
                    self.dropdown_open = None
            elif event.type == pygame.MOUSEWHEEL:
                # scroll dropdown if open
                if self.dropdown_open and self._dropdown_rect:
                    _, items, _, _ = self._dropdown_rect
                    max_scroll = max(0, len(items) - MAX_VISIBLE)
                    # event.y: up=1, down=-1 → invert to natural scrolling
                    self.drop_scroll = max(
                        0, min(self.drop_scroll - event.y, max_scroll)
                    )
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = pygame.mouse.get_pos()
                if self._handle_hud_click(mx, my):
                    continue
                if winner(self.state) is not None:
                    continue
                agent = self.x_agent if self.current_player == X else self.o_agent
                if agent is not None:
                    continue
                idx = pos_to_cell(mx, my)
                if idx is None or self.state[idx] != EMPTY:
                    continue
                self.apply_and_step(idx)
                self.need_ai_tick = True
        return True

    def _handle_hud_click(self, mx, my) -> bool:
        if not self.hud_rect.collidepoint(mx, my):
            self.dropdown_open = None
            return False

        # dropdown click?
        if self._dropdown_rect:
            menu_rect, items, start, end = self._dropdown_rect
            if menu_rect.collidepoint(mx, my):
                idx = (my - menu_rect.top) // ITEM_H
                idx = int(idx) + start
                if 0 <= idx < len(items):
                    label, selectable = items[idx]
                    if selectable:
                        choice = label
                        if self.dropdown_open == "x":
                            self.x_agent_name = choice
                        else:
                            self.o_agent_name = choice
                        self.set_agents(self.x_agent_name, self.o_agent_name)
                        self.dropdown_open = None
                        self.new_game()
                        return True
                return True
            else:
                self.dropdown_open = None  # click outside closes

        x_box = self._boxes.get("x")
        o_box = self._boxes.get("o")
        n_box = self._boxes.get("new")
        if x_box and x_box.collidepoint(mx, my):
            self.dropdown_open = "x"
            # reset scroll when opening
            self.drop_scroll = 0
            return True
        if o_box and o_box.collidepoint(mx, my):
            self.dropdown_open = "o"
            self.drop_scroll = 0
            return True
        if n_box and n_box.collidepoint(mx, my):
            self.new_game()
            return True
        return True


# ---------- launcher ----------
def launch():
    NeonTicTacToe().run()


if __name__ == "__main__":
    launch()
