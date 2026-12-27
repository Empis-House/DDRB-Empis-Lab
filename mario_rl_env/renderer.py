"""
renderer.py – Pygame-based renderer for the Mario RL environment.

Uses coloured rectangles by default.  If PNG sprites are placed in
  mario_rl_env/sprites/
they are loaded automatically and the coloured-rectangle fallback is
kept for any sprite that is missing.

Run  tools/download_smb_sprites.py  to populate the sprites folder.

Usage
-----
  renderer = Renderer(tilemap)
  renderer.init()            # call once to create the window
  surface = renderer.draw(game_state)
  renderer.flip()            # blit to screen and advance display
  renderer.close()
"""

from __future__ import annotations
import os
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _PYGAME_AVAILABLE = False

try:
    from .constants import (
        TILE_SIZE, SCREEN_W, SCREEN_H, SCREEN_TILES_W, SCREEN_TILES_H,
        KOOPA_SHELL_WARNING_FRAMES,
        COL_SKY, COL_GROUND, COL_BRICK, COL_QUESTION, COL_QUESTION_USED, COL_COIN,
        COL_MUSHROOM,
        COL_PIPE_DARK, COL_PIPE_LITE, COL_PIPE_RED_DARK, COL_PIPE_RED_LITE,
        COL_PIPE_BLUE_DARK, COL_PIPE_BLUE_LITE, COL_MARIO, COL_MARIO_BIG,
        COL_GOOMBA, COL_GOOMBA_DEAD, COL_HUD_BG, COL_WHITE,
    )
    from .tilemap import TileMap, TileType
    from .entities import (
        Mario, Mushroom, FlyingKoopa, MarioState, GoombaState, KoopaState,
    )
    from .game_state import GameState
    if _PYGAME_AVAILABLE:
        from . import ui
except ImportError:
    from constants import (
        TILE_SIZE, SCREEN_W, SCREEN_H, SCREEN_TILES_W, SCREEN_TILES_H,
        KOOPA_SHELL_WARNING_FRAMES,
        COL_SKY, COL_GROUND, COL_BRICK, COL_QUESTION, COL_QUESTION_USED, COL_COIN,
        COL_MUSHROOM,
        COL_PIPE_DARK, COL_PIPE_LITE, COL_PIPE_RED_DARK, COL_PIPE_RED_LITE,
        COL_PIPE_BLUE_DARK, COL_PIPE_BLUE_LITE, COL_MARIO, COL_MARIO_BIG,
        COL_GOOMBA, COL_GOOMBA_DEAD, COL_HUD_BG, COL_WHITE,
    )
    from tilemap import TileMap, TileType
    from entities import (
        Mario, Mushroom, FlyingKoopa, MarioState, GoombaState, KoopaState,
    )
    from game_state import GameState
    if _PYGAME_AVAILABLE:
        import ui


# ── Tile colour lookup ────────────────────────────────────────────────────────

TILE_COLORS = {
    TileType.COIN:           COL_COIN,
    TileType.GROUND:         COL_GROUND,
    TileType.BRICK:          COL_BRICK,
    TileType.CANNON_BODY:    (45, 48, 55),
    TileType.CANNON_HEAD:    (65, 68, 76),
    TileType.QUESTION:       COL_QUESTION,
    TileType.QUESTION_MUSHROOM: COL_QUESTION,
    TileType.QUESTION_USED:  COL_QUESTION_USED,
    TileType.PIPE_TOP_LEFT:  COL_PIPE_DARK,
    TileType.PIPE_TOP_RIGHT: COL_PIPE_DARK,
    TileType.PIPE_LEFT:      COL_PIPE_LITE,
    TileType.PIPE_RIGHT:     COL_PIPE_LITE,
    TileType.PIPE_RED_TOP_LEFT:   COL_PIPE_RED_DARK,
    TileType.PIPE_RED_TOP_RIGHT:  COL_PIPE_RED_DARK,
    TileType.PIPE_RED_LEFT:       COL_PIPE_RED_LITE,
    TileType.PIPE_RED_RIGHT:      COL_PIPE_RED_LITE,
    TileType.PIPE_BLUE_TOP_LEFT:  COL_PIPE_BLUE_DARK,
    TileType.PIPE_BLUE_TOP_RIGHT: COL_PIPE_BLUE_DARK,
    TileType.PIPE_BLUE_LEFT:      COL_PIPE_BLUE_LITE,
    TileType.PIPE_BLUE_RIGHT:     COL_PIPE_BLUE_LITE,
}


# ── Sprite loader ─────────────────────────────────────────────────────────────

class _SpriteLoader:
    """
    Loads individual PNG sprites from the ``sprites/`` folder next to this
    file.  Returns scaled ``pygame.Surface`` objects, or ``None`` when a file
    is absent (renderer falls back to rectangles).

    Expected filenames (all PNG, transparent background):
      mario_small_stand.png  mario_small_walk1.png  mario_small_walk2.png
      mario_small_jump.png   mario_big_stand.png    mario_big_walk1.png
      mario_big_walk2.png    mario_big_jump.png     mario_dead.png
      goomba_walk1.png       goomba_walk2.png       goomba_squish.png
      tile_ground.png        tile_brick.png         tile_question.png
      tile_question_used.png tile_coin.png
      tile_pipe_tl.png       tile_pipe_tr.png       tile_pipe_l.png
      tile_pipe_r.png        tile_pipe_red_tl.png   tile_pipe_red_tr.png
      tile_pipe_red_l.png    tile_pipe_red_r.png    tile_pipe_blue_tl.png
      tile_pipe_blue_tr.png  tile_pipe_blue_l.png   tile_pipe_blue_r.png

    """

    _SPRITES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sprites")

    def __init__(self) -> None:
        # cache: (name, w, h) → Surface | None
        self._cache: Dict[Tuple[str, int, int], Optional["pygame.Surface"]] = {}

    def get(self, name: str, w: int, h: int) -> Optional["pygame.Surface"]:
        """Return a surface scaled to (w, h), or None if the sprite is missing."""
        key = (name, w, h)
        if key not in self._cache:
            self._cache[key] = self._load(name, w, h)
        return self._cache[key]

    def _load(self, name: str, w: int, h: int) -> Optional["pygame.Surface"]:
        path = os.path.join(self._SPRITES_DIR, f"{name}.png")
        if not os.path.isfile(path):
            return None
        try:
            raw = pygame.image.load(path).convert_alpha()
            if raw.get_size() == (w, h):
                return raw
            return pygame.transform.scale(raw, (w, h))
        except Exception:
            return None

    @property
    def available(self) -> bool:
        """True if the sprites directory exists and contains at least one PNG."""
        if not os.path.isdir(self._SPRITES_DIR):
            return False
        return any(f.endswith(".png") for f in os.listdir(self._SPRITES_DIR))


# Tile type → sprite name mapping
_TILE_SPRITE: Dict["TileType", str] = {}   # filled after TileType is imported


def _init_tile_sprite_map() -> None:
    global _TILE_SPRITE
    _TILE_SPRITE = {
        TileType.GROUND:             "tile_ground",
        TileType.BRICK:              "tile_brick",
        TileType.QUESTION:           "tile_question",
        TileType.QUESTION_MUSHROOM:  "tile_question",
        TileType.QUESTION_USED:      "tile_question_used",
        TileType.COIN:               "tile_coin",
        TileType.PIPE_TOP_LEFT:      "tile_pipe_tl",
        TileType.PIPE_TOP_RIGHT:     "tile_pipe_tr",
        TileType.PIPE_LEFT:          "tile_pipe_l",
        TileType.PIPE_RIGHT:         "tile_pipe_r",
        TileType.PIPE_RED_TOP_LEFT:  "tile_pipe_red_tl",
        TileType.PIPE_RED_TOP_RIGHT: "tile_pipe_red_tr",
        TileType.PIPE_RED_LEFT:      "tile_pipe_red_l",
        TileType.PIPE_RED_RIGHT:     "tile_pipe_red_r",
        TileType.PIPE_BLUE_TOP_LEFT: "tile_pipe_blue_tl",
        TileType.PIPE_BLUE_TOP_RIGHT:"tile_pipe_blue_tr",
        TileType.PIPE_BLUE_LEFT:     "tile_pipe_blue_l",
        TileType.PIPE_BLUE_RIGHT:    "tile_pipe_blue_r",
    }


# ── Renderer ──────────────────────────────────────────────────────────────────

class Renderer:
    """
    Pygame renderer.  Can run in *headless* mode (``headless=True``),
    which skips creating a window and returns surfaces as numpy arrays
    via ``get_rgb_array()``.
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self._surface: Optional["pygame.Surface"] = None
        self._screen:  Optional["pygame.Surface"] = None
        self._clock    = None
        self._window_scale: float = 1.7
        self._hud_height: int = 72
        self.show_debug = True      # physics, reward and diagnostics over the game
        self.show_progress = True   # meaningless when the level keeps growing
        self._last_gs: Optional[GameState] = None
        self._hud_extra_line: str = ""
        self._overlay_box_lines: List[str] = []
        self._overlay_alert = False
        self._pipe_effect: Optional[Tuple[float, float, List[str]]] = None
        self._initialised = False
        self._sprites = _SpriteLoader()
        self._use_sprites = True
        # Observations are drawn straight into numpy memory: _obs_surface is a
        # view of _obs_pixels, so no surface → array conversion is needed.
        self._obs_pixels: Optional[np.ndarray] = None
        self._obs_surface: Optional["pygame.Surface"] = None
        # tile id → pre-drawn plain-shape tile
        self._tile_stamps: Dict[int, "pygame.Surface"] = {}

    def set_hud_extra_line(self, text: str) -> None:
        """Set optional line of caller-provided diagnostics (see ``show_debug``)."""
        self._hud_extra_line = str(text or "")

    def set_overlay_box_lines(self, lines: List[str]) -> None:
        """
        Set top-right in-game overlay text lines. "NAME  value" (two spaces, no colon
        in the name) is shown as a counter, a first line without value as a heading
        and the rest as notes.
        """
        self._overlay_box_lines = [str(line) for line in (lines or []) if str(line).strip()]

    def set_overlay_alert(self, alert: bool) -> None:
        """Turn the first overlay line red, e.g. when the time is running out."""
        self._overlay_alert = bool(alert)

    def set_pipe_effect(self, effect: Optional[Tuple[float, float, List[str]]]) -> None:
        """
        Set the pipe-travel effect: (sink, view, lines), or None for no effect.

        ``sink`` is how deep Mario is in the pipe below him and ``view`` how open
        the circular view around him is, both in [0, 1]. ``lines`` are centred
        on the screen. Agent observations never show it.
        """
        self._pipe_effect = effect

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def init(self) -> None:
        if self._initialised:
            return
        if not _PYGAME_AVAILABLE:
            raise RuntimeError("pygame is required for rendering. "
                               "Install with: pip install pygame")
        if self.headless:
            import os
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        pygame.init()
        self._window_scale = _read_window_scale()
        if not self.headless:
            window_w = max(1, int(SCREEN_W * self._window_scale))
            game_h = max(1, int(SCREEN_H * self._window_scale))
            # Leave room for the title bar and the taskbar on small desktops.
            desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
            room = min(1.0, desktop_w / window_w,
                       max(1, desktop_h - 100 - self._hud_height) / game_h)
            window_w, game_h = int(window_w * room), int(game_h * room)
            window_h = game_h + self._hud_height
            self._screen = pygame.display.set_mode((window_w, window_h), pygame.RESIZABLE)
            pygame.display.set_caption("Mario RL")
        self._surface = pygame.Surface((SCREEN_W, SCREEN_H))
        self._obs_pixels = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
        self._obs_surface = pygame.image.frombuffer(
            self._obs_pixels, (SCREEN_W, SCREEN_H), "RGB"
        )
        self._clock = pygame.time.Clock()
        _init_tile_sprite_map()
        self._initialised = True

    def close(self) -> None:
        # Headless (training) renderers are created/closed every episode; keep
        # pygame initialised for them so fonts/handles are reused, not reopened.
        if (self._initialised and not self.headless
                and _PYGAME_AVAILABLE and pygame.get_init()):
            pygame.quit()
        self._initialised = False
        self._screen = None
        self._surface = None
        self._obs_surface = None
        self._obs_pixels = None
        self._tile_stamps.clear()
        self._clock = None

    # ── Main draw entry ───────────────────────────────────────────────────────

    def draw(self, gs: GameState) -> None:
        """Render the current game state onto the internal surface."""
        if not self._initialised:
            self.init()

        self._draw_scene(self._surface, gs)
        if self._pipe_effect is not None:
            self._draw_pipe_view(self._surface, gs)
        self._last_gs = gs

    def get_observation_array(
        self, gs: GameState, target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Render ``gs`` as an agent observation: always plain shapes, no sprites.

        Agents therefore see the same pixels whether or not a window is open.
        Drawn on a separate surface, so the displayed frame is unaffected.
        ``target_size`` is as in :meth:`get_rgb_array`.
        """
        if not self._initialised:
            self.init()
        self._use_sprites = False
        try:
            self._draw_scene(self._obs_surface, gs)
        finally:
            self._use_sprites = True
        if target_size is None:
            return self._obs_pixels.copy()
        return _surface_to_array(self._obs_surface, target_size)

    def _sprite(self, name: str, w: int, h: int) -> Optional["pygame.Surface"]:
        return self._sprites.get(name, w, h) if self._use_sprites else None

    def _draw_scene(self, surf: "pygame.Surface", gs: GameState) -> None:
        surf.fill(COL_SKY)
        #self._draw_backdrop(surf, gs)

        # viewport offset: keep Mario centred horizontally
        cam_x = self._camera_x(gs)

        self._draw_tiles(surf, gs.tilemap, cam_x)
        self._draw_goombas(surf, gs.goombas, cam_x)
        self._draw_contextual_enemies(surf, gs, cam_x)
        self._draw_mushrooms(surf, gs.mushrooms, cam_x)
        if self._pipe_effect is not None and self._use_sprites:
            # Cut at his feet, so he goes down inside the pipe and not over it.
            surf.set_clip(pygame.Rect(0, 0, SCREEN_W, int(gs.mario.y) + gs.mario.h))
            self._draw_mario(surf, gs.mario, cam_x, gs.step_count, self._pipe_effect[0])
            surf.set_clip(None)
        else:
            self._draw_mario(surf, gs.mario, cam_x, gs.step_count)

    def _draw_pipe_view(self, surf: "pygame.Surface", gs: GameState) -> None:
        _, view, lines = self._pipe_effect
        if view < 1.0:
            hole = (255, 0, 255)
            mask = pygame.Surface((SCREEN_W, SCREEN_H))
            mask.set_colorkey(hole)
            cx, cy = int(gs.mario.cx) - gs.cam_x, int(gs.mario.cy)
            reach = np.hypot(max(cx, SCREEN_W - cx), max(cy, SCREEN_H - cy))
            radius = int(view * reach)
            if radius > 0:
                pygame.draw.circle(mask, hole, (cx, cy), radius)
            surf.blit(mask, (0, 0))
        font = _shared_font(48, bold=True)
        labels = [font.render(line, True, COL_WHITE) for line in lines]
        y = (SCREEN_H - sum(label.get_height() + 8 for label in labels)) // 2
        for label in labels:
            surf.blit(label, ((SCREEN_W - label.get_width()) // 2, y))
            y += label.get_height() + 8

    def flip(self, fps: int = 60) -> None:
        """Blit surface → screen and tick clock."""
        if not self._initialised or not _PYGAME_AVAILABLE or not pygame.get_init():
            return
        if not self.headless and self._screen is not None:
            self.compose()
            pygame.display.flip()
        if self._clock:
            self._clock.tick(fps)

    def compose(self, overlay: bool = True) -> None:
        """
        Lay out the last drawn frame and the HUD on the window, without showing it.
        Menus leave out the boxes that go over the game.
        """
        screen_w, screen_h = self._screen.get_size()
        game_h = max(1, screen_h - self._hud_height)

        # Use fit-downscale when window is smaller than native resolution.
        # Otherwise, use integer upscaling to keep pixel-art edges crisp.
        scale = min(screen_w / SCREEN_W, game_h / SCREEN_H)
        if scale >= 1.0:
            scale = int(scale)
        size = (max(1, int(SCREEN_W * scale)), max(1, int(SCREEN_H * scale)))
        frame = self._surface
        if size != frame.get_size():
            frame = pygame.transform.scale(frame, size)

        self._screen.fill((0, 0, 0))
        view = frame.get_rect(center=(screen_w // 2, game_h // 2))
        self._screen.blit(frame, view)

        if overlay:
            self._draw_overlay_box(self._screen, view)
        if overlay and self.show_debug:
            self._draw_debug_box(self._screen, view)
        self._draw_hud_panel(self._screen, pygame.Rect(0, game_h, screen_w, self._hud_height))

    def get_rgb_array(
        self, target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Return the rendered frame as (H, W, 3) uint8 numpy array.

        ``target_size`` is an optional (width, height), as in pygame. The frame
        is resized by SDL (nearest neighbour) before being copied to numpy; the
        internal surface is left untouched.
        """
        if not self._initialised:
            self.init()
        return _surface_to_array(self._surface, target_size)

    # ── Camera ────────────────────────────────────────────────────────────────

    def _camera_x(self, gs: GameState) -> int:
        return gs.cam_x

    # ── Backdrop ─────────────────────────────────────────────────────────────

    def _draw_backdrop(self, surf: "pygame.Surface", gs: GameState) -> None:
        horizon = int(SCREEN_H * 0.65)
        hill_dark = (67, 137, 68)
        hill_light = (135, 206, 127)

        for y in range(0, horizon + 1):
            t = max(0.0, min(1.0, y / max(1, horizon)))
            r = 75
            g = 195
            b = 255
            pygame.draw.line(surf, (r, g, b), (0, y), (SCREEN_W, y))

        hill_y = horizon + 28
        for x in range(0, SCREEN_W + 1, 48):
            center = x + (gs.mario.cx * 0.08) % 48
            pygame.draw.ellipse(surf, hill_light, (center - 60, hill_y, 140, 80))
            pygame.draw.ellipse(surf, hill_dark, (center - 22, hill_y + 16, 120, 70))

    # ── Tile drawing ──────────────────────────────────────────────────────────

    def _draw_tiles(self, surf: "pygame.Surface",
                    tm: TileMap, cam_x: int) -> None:
        col_lo = cam_x // TILE_SIZE
        col_hi = min(col_lo + SCREEN_TILES_W + 1, tm.width)
        row_hi = tm.height

        visible = tm.tiles[:row_hi, col_lo:col_hi].tolist()
        x0 = col_lo * TILE_SIZE - cam_x

        if not self._use_sprites:
            stamps = self._tile_stamps
            blits = []
            # pygame paints a 1px outline two pixels thick when only two pixels
            # of the tile are on screen.  Draw those edge tiles directly so
            # observations stay identical to drawing every tile from scratch.
            sliver_x = (2 - TILE_SIZE, SCREEN_W - 2)
            for row, tile_ids in enumerate(visible):
                ry = row * TILE_SIZE
                for i, tile_id in enumerate(tile_ids):
                    if tile_id:  # 0 is AIR
                        rx = x0 + i * TILE_SIZE
                        if rx in sliver_x:
                            self._draw_tile(surf, TileType(tile_id), rx, ry)
                            continue
                        stamp = stamps.get(tile_id)
                        if stamp is None:
                            stamp = self._make_tile_stamp(tile_id)
                        blits.append((stamp, (rx, ry)))
            surf.blits(blits, False)
            return

        for row, tile_ids in enumerate(visible):
            for i, tile_id in enumerate(tile_ids):
                if tile_id:
                    self._draw_tile(
                        surf, TileType(tile_id), x0 + i * TILE_SIZE, row * TILE_SIZE
                    )

    def _make_tile_stamp(self, tile_id: int) -> "pygame.Surface":
        """Draw a plain-shape tile once so later frames only need to copy it."""
        # Draw in the default format first: glyph edges blend to slightly
        # different colours on a 24-bit surface such as _obs_surface.
        stamp = pygame.Surface((TILE_SIZE, TILE_SIZE))
        self._draw_tile(stamp, TileType(tile_id), 0, 0)
        stamp = stamp.convert(self._obs_surface)
        self._tile_stamps[tile_id] = stamp
        return stamp

    def _draw_tile(self, surf: "pygame.Surface", t: TileType, rx: int, ry: int) -> None:
        rect = pygame.Rect(rx, ry, TILE_SIZE, TILE_SIZE)

        # ── sprite path ──
        sprite_name = _TILE_SPRITE.get(t)
        if sprite_name:
            spr = self._sprite(sprite_name, TILE_SIZE, TILE_SIZE)
            if spr is not None:
                surf.blit(spr, (rx, ry))
                return

        # ── rectangle fallback ──
        color = TILE_COLORS.get(t, COL_GROUND)
        pygame.draw.rect(surf, color, rect)
        pygame.draw.rect(surf, _darken(color, 0.7), rect, 1)

        if t in (TileType.QUESTION, TileType.QUESTION_MUSHROOM):
            _blit_char(surf, '?', rx, ry, COL_HUD_BG, TILE_SIZE)
        elif t == TileType.CANNON_HEAD:
            _blit_char(surf, 'B', rx, ry, COL_WHITE, TILE_SIZE)
        elif t == TileType.CANNON_BODY:
            _blit_char(surf, 'b', rx, ry, COL_WHITE, TILE_SIZE)

        if t == TileType.COIN:
            coin_r = max(4, TILE_SIZE // 4)
            pygame.draw.circle(
                surf,
                (255, 245, 90),
                (rx + TILE_SIZE // 2, ry + TILE_SIZE // 2),
                coin_r,
            )

        if t in (
            TileType.PIPE_TOP_LEFT,
            TileType.PIPE_LEFT,
            TileType.PIPE_RED_TOP_LEFT,
            TileType.PIPE_RED_LEFT,
            TileType.PIPE_BLUE_TOP_LEFT,
            TileType.PIPE_BLUE_LEFT,
        ):
            stripe = pygame.Rect(rx + 4, ry + 4,
                                TILE_SIZE // 5, TILE_SIZE - 8)
            stripe_color = (120, 220, 100)
            if t in (TileType.PIPE_RED_TOP_LEFT, TileType.PIPE_RED_LEFT):
                stripe_color = (255, 170, 170)
            elif t in (TileType.PIPE_BLUE_TOP_LEFT, TileType.PIPE_BLUE_LEFT):
                stripe_color = (180, 210, 255)
            pygame.draw.rect(surf, stripe_color, stripe)

    # ── Mario drawing ─────────────────────────────────────────────────────────

    def _draw_mario(self, surf: "pygame.Surface",
                    mario: Mario, cam_x: int, step: int,
                    sink: Optional[float] = None) -> None:
        if mario.state == MarioState.DEAD:
            if (step // 4) % 2 == 0:
                return
        # During a pipe effect ``step`` stands still, so blinking could hide him.
        if sink is None and mario.invincible_frames > 0 and (step // 3) % 2 == 0:
            return

        w, h = mario.w, mario.h
        rx = int(mario.x) - cam_x
        ry = int(mario.y) + int((sink or 0.0) * h)

        # ── pick sprite name ──
        if mario.state == MarioState.DEAD:
            sprite_name = "mario_dead"
        else:
            prefix = "mario_big" if mario.state == MarioState.BIG else "mario_small"
            if mario.crouching:
                sprite_name = "mario_big_crouch"
            elif not mario.on_ground:
                sprite_name = f"{prefix}_jump"
            elif abs(mario.vx) > 0.3:
                frame = (step // 6) % 2 + 1
                sprite_name = f"{prefix}_walk{frame}"
            else:
                sprite_name = f"{prefix}_stand"

        spr = self._sprite(sprite_name, w, h)
        if spr is not None:
            if not mario.facing_right:
                spr = pygame.transform.flip(spr, True, False)
            surf.blit(spr, (rx, ry))
            return

        # ── rectangle fallback ──
        body_color = COL_MARIO_BIG if mario.state == MarioState.BIG else COL_MARIO
        hat_h = max(6, h // 4)
        if mario.crouching:
            body_y = ry + h // 3
            pygame.draw.rect(
                surf, body_color, pygame.Rect(rx, body_y, w, h - h // 3)
            )
            hat_w = int(w * 0.9)
            hat_x = rx if mario.facing_right else rx + w - hat_w
            pygame.draw.rect(
                surf, (180, 20, 0),
                pygame.Rect(hat_x, ry + h // 6, hat_w, hat_h),
            )
            eye_y = body_y + 2
        else:
            pygame.draw.rect(surf, body_color,
                             pygame.Rect(rx, ry + hat_h, w, h - hat_h))
            hat_w = int(w * 0.8)
            hat_x = rx + (w - hat_w) // 2 if mario.facing_right else rx
            pygame.draw.rect(surf, (180, 20, 0),
                             pygame.Rect(hat_x, ry, hat_w, hat_h))
            eye_y = ry + hat_h + 2
        eye_x = rx + (w * 3 // 4 if mario.facing_right else w // 4)
        pygame.draw.circle(surf, (0, 0, 0), (eye_x, eye_y), 2)

    # ── Goomba drawing ────────────────────────────────────────────────────────

    def _draw_mushrooms(
        self, surf: "pygame.Surface", mushrooms: list[Mushroom], cam_x: int
    ) -> None:
        for mushroom in mushrooms:
            if not mushroom.active:
                continue
            x = int(mushroom.x) - cam_x
            y = int(mushroom.y)
            cap_h = mushroom.h // 2
            pygame.draw.ellipse(
                surf, COL_MUSHROOM,
                pygame.Rect(x, y, mushroom.w, cap_h + 4),
            )
            pygame.draw.rect(
                surf, (245, 235, 205),
                pygame.Rect(x + mushroom.w // 3, y + cap_h, mushroom.w // 3,
                            mushroom.h - cap_h),
            )
            spot_radius = max(2, mushroom.w // 10)
            for spot_x in (x + mushroom.w // 3, x + mushroom.w * 2 // 3):
                pygame.draw.circle(
                    surf, COL_WHITE, (spot_x, y + cap_h // 2), spot_radius
                )

    def _draw_goombas(self, surf: "pygame.Surface",
                      goombas: list, cam_x: int) -> None:
        for g in goombas:
            if g.state == GoombaState.DEAD:
                continue
            rx = int(g.x) - cam_x
            ry = int(g.y)

            if g.state == GoombaState.SQUISHED:
                spr = self._sprite("goomba_squish", g.w, max(4, g.h // 3))
                if spr is not None:
                    surf.blit(spr, (rx, ry + g.h - max(4, g.h // 3)))
                    continue
                sq_h = max(4, g.h // 3)
                pygame.draw.rect(surf, COL_GOOMBA_DEAD,
                                 pygame.Rect(rx, ry + g.h - sq_h, g.w, sq_h))
            else:
                frame = (getattr(g, "_step", 0) // 10) % 2 + 1
                spr = self._sprite(f"goomba_walk{frame}", g.w, g.h)
                if spr is not None:
                    surf.blit(spr, (rx, ry))
                    continue
                # fallback
                pygame.draw.rect(surf, COL_GOOMBA,
                                 pygame.Rect(rx, ry, g.w, g.h))
                ex = rx + g.w // 4
                pygame.draw.line(surf, (0, 0, 0),
                                 (ex, ry + 5), (ex + g.w // 4, ry + 9), 2)
                ex2 = rx + g.w * 3 // 4
                pygame.draw.line(surf, (0, 0, 0),
                                 (ex2, ry + 9), (ex2 - g.w // 4, ry + 5), 2)

    def _draw_contextual_enemies(
        self, surf: "pygame.Surface", gs: GameState, cam_x: int
    ) -> None:
        for plant in gs.piranha_plants:
            if not plant.active:
                continue
            x, y = int(plant.x) - cam_x, int(plant.y)
            pygame.draw.rect(
                surf, (35, 155, 45),
                pygame.Rect(x + plant.w // 3, y + plant.h // 3,
                            plant.w // 3, plant.h * 2 // 3),
            )
            pygame.draw.ellipse(
                surf, (210, 45, 45),
                pygame.Rect(x, y, plant.w, plant.h // 2),
            )
            pygame.draw.circle(
                surf, COL_WHITE,
                (x + plant.w // 3, y + plant.h // 4), max(2, plant.w // 12),
            )

        for koopa in gs.koopas:
            if not koopa.is_alive():
                continue
            if (
                koopa.state == KoopaState.IN_SHELL
                and koopa.shell_timer <= KOOPA_SHELL_WARNING_FRAMES
                and koopa.shell_timer > 0
                and (koopa.shell_timer // 5) % 2 == 0
            ):
                continue
            x, y = int(koopa.x) - cam_x, int(koopa.y)
            shell_color = (30, 155, 55) if not koopa.turns_at_edges else (210, 55, 45)
            if koopa.state in (KoopaState.IN_SHELL, KoopaState.SHELL_SLIDING):
                pygame.draw.ellipse(
                    surf, shell_color,
                    pygame.Rect(x, y + koopa.h // 3, koopa.w, koopa.h * 2 // 3),
                )
            else:
                pygame.draw.ellipse(
                    surf, shell_color,
                    pygame.Rect(x, y + koopa.h // 4, koopa.w, koopa.h * 3 // 4),
                )
                pygame.draw.rect(
                    surf, (245, 205, 145),
                    pygame.Rect(x + koopa.w // 3, y, koopa.w // 3, koopa.h // 2),
                )
            if isinstance(koopa, FlyingKoopa) and koopa.wings:
                pygame.draw.ellipse(
                    surf, COL_WHITE,
                    pygame.Rect(x - koopa.w // 4, y, koopa.w // 2, koopa.h // 3),
                )
                pygame.draw.ellipse(
                    surf, COL_WHITE,
                    pygame.Rect(x + koopa.w * 3 // 4, y, koopa.w // 2, koopa.h // 3),
                )

        for bullet in gs.bullet_bills:
            if not bullet.active:
                continue
            x, y = int(bullet.x) - cam_x, int(bullet.y)
            pygame.draw.ellipse(
                surf, (35, 35, 40),
                pygame.Rect(x, y, bullet.w, bullet.h),
            )
            pygame.draw.circle(
                surf, COL_WHITE,
                (x + bullet.w * 2 // 3, y + bullet.h // 3),
                max(2, bullet.h // 10),
            )

    # ── HUD ───────────────────────────────────────────────────────────────────

    def _draw_overlay_box(self, screen: "pygame.Surface", view: "pygame.Rect") -> None:
        rows = []  # (name, value, size, colour)
        for i, line in enumerate(self._overlay_box_lines[:6]):
            name, _, value = line.partition("  ")
            if value and ":" not in name:
                alert = self._overlay_alert and i == 0
                rows.append((name, value.strip(), 22, ui.RED if alert else ui.TEXT))
            elif i == 0:
                rows.append((line, "", 16, ui.ACCENT))
            else:
                rows.append((line, "", 14, ui.MUTED))
        if not rows:
            return

        widths = [
            ui.font(15).size(name)[0] + 16 + ui.font(size, True).size(value)[0] if value
            else ui.font(size, size > 14).size(name)[0]
            for name, value, size, _ in rows
        ]
        pad = 14
        # Rounded up, so the box does not shiver while the clock runs.
        width = -(-(max(widths) + 2 * pad) // 20) * 20
        height = sum(size + 10 for _, _, size, _ in rows) + 2 * pad - 6
        rect = pygame.Rect(0, 0, width, height)
        rect.topright = (view.right - 12, view.y + 12)
        ui.box(screen, rect, ui.BG, ui.RED if self._overlay_alert else ui.LINE, alpha=215)

        y = rect.y + pad
        for name, value, size, color in rows:
            middle = y + size // 2
            if value:
                ui.text(screen, name, (rect.x + pad, middle), 15, ui.MUTED, anchor="midleft")
                ui.text(screen, value, (rect.right - pad, middle), size, color, True, "midright")
            else:
                ui.text(screen, name, (rect.x + pad, middle), size, color, size > 14, "midleft")
            y += size + 10

    def _draw_debug_box(self, screen: "pygame.Surface", view: "pygame.Rect") -> None:
        gs = self._last_gs
        if gs is None:
            return
        m = gs.mario
        lines = [
            f"X {int(m.x):05d}  Y {int(m.y):03d}  VX {m.vx:+5.2f}  VY {m.vy:+6.2f}  GROUND {int(m.on_ground)}",
            f"STEP {gs.step_count:05d}  GOOMBAS {len(gs.goombas):02d}  REWARD {gs.total_reward:+8.2f}",
        ]
        if self._hud_extra_line:
            lines.append(self._hud_extra_line)
        rect = pygame.Rect(view.x + 12, view.y + 12,
                           max(ui.font(14).size(line)[0] for line in lines) + 24, 20 * len(lines) + 16)
        ui.box(screen, rect, ui.BG, None, radius=8, alpha=190)
        for i, line in enumerate(lines):
            ui.text(screen, line, (rect.x + 12, rect.y + 9 + 20 * i), 14, ui.ACCENT)

    def _draw_hud_panel(self, screen: "pygame.Surface", panel: "pygame.Rect") -> None:
        gs = self._last_gs
        if gs is None:
            return
        pygame.draw.rect(screen, ui.BG, panel)
        pygame.draw.line(screen, ui.LINE, panel.topleft, panel.topright, 2)

        m = gs.mario
        stats = [
            ("SCORE", f"{m.score:06d}", ui.TEXT),
            ("COINS", f"{m.coins:02d}", ui.ACCENT),
            ("KILLS", f"{m.kills:02d}", ui.TEXT),
            ("MARIO", m.state.name, ui.GREEN if m.state == MarioState.BIG else ui.TEXT),
            ("DISTANCE", f"{max(0, int(m.x // TILE_SIZE))}", ui.TEXT),
        ]
        x, gap = panel.x + 20, 36 if panel.w >= 900 else 18
        for name, value, color in stats:
            width = max(ui.font(14).size(name)[0], ui.font(26, True).size(value)[0])
            if x + width > panel.right - 20:
                return
            ui.text(screen, name, (x, panel.y + 12), 14, ui.MUTED)
            ui.text(screen, value, (x, panel.y + 32), 26, color, True)
            # The columns keep their place while the numbers grow.
            x += max(width, 90 if panel.w >= 900 else 0) + gap

        bar = pygame.Rect(x, panel.y + 40, panel.right - 20 - x, 12)
        if not self.show_progress or bar.w < 120:
            return
        goal_x = max(1, (gs.tilemap.width - 4) * TILE_SIZE)
        progress = max(0.0, min(1.0, m.x / goal_x))
        ui.text(screen, "PROGRESS", (bar.x, panel.y + 12), 14, ui.MUTED)
        ui.text(screen, f"{progress * 100:.0f}%", (bar.right, panel.y + 12), 14, ui.TEXT, anchor="topright")
        pygame.draw.rect(screen, ui.PANEL, bar, border_radius=6)
        filled = bar.copy()
        filled.w = int(bar.w * progress)
        if filled.w:
            pygame.draw.rect(screen, ui.GREEN, filled, border_radius=6)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _surface_to_array(
    surf: "pygame.Surface", target_size: Optional[Tuple[int, int]]
) -> np.ndarray:
    if target_size is not None:
        surf = pygame.transform.scale(surf, target_size)
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def _darken(color: Tuple, factor: float) -> Tuple:
    return tuple(int(c * factor) for c in color)


_CHAR_FONTS: Dict[int, "pygame.font.Font"] = {}
_SHARED_FONTS: Dict[Tuple[int, bool], "pygame.font.Font"] = {}


def _shared_font(size: int, bold: bool = False) -> "pygame.font.Font":
    """Return a process-wide cached default font (one open file handle each)."""
    key = (size, bold)
    font = _SHARED_FONTS.get(key)
    if font is None:
        font = pygame.font.Font(None, size)
        font.set_bold(bold)
        if not _SHARED_FONTS:
            # Fonts are unusable after pygame.quit(); drop the cache then.
            pygame.register_quit(_SHARED_FONTS.clear)
        _SHARED_FONTS[key] = font
    return font


def _char_font(size: int) -> "pygame.font.Font":
    """Return the cached bold default font of the given size."""
    font = _CHAR_FONTS.get(size)
    if font is None:
        font = pygame.font.Font(None, size)
        font.set_bold(True)
        if not _CHAR_FONTS:
            # Fonts are unusable after pygame.quit(), even if pygame is re-initialised.
            pygame.register_quit(_CHAR_FONTS.clear)
        _CHAR_FONTS[size] = font
    return font


def _blit_char(surf: "pygame.Surface", char: str,
               tx: int, ty: int, color, size: int) -> None:
    try:
        font = _char_font(size - 4)
        label = font.render(char, True, color)
        surf.blit(label, (tx + (size - label.get_width()) // 2,
                          ty + (size - label.get_height()) // 2))
    except Exception:
        pass


def _read_window_scale() -> float:
    """Read optional renderer window scale from env var MARIO_WINDOW_SCALE."""
    raw = os.environ.get("MARIO_WINDOW_SCALE", "0.5")
    try:
        value = float(raw)
    except ValueError:
        return 0.5
    return max(1.0, min(value, 4.0))
