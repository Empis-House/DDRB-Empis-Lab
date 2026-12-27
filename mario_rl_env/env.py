"""
env.py – Gymnasium-compatible Super Mario Bros. environment.

────────────────────────────────────────────────────────────────
Observation modes (set via ``obs_mode`` constructor arg):
  'rgb'      – (H, W, 3) uint8 raw pixel frame (default; see ``rgb_size``).
               Always drawn as plain shapes, even when the window shows sprites.
  'tiles'    – (OBS_TILES_H, OBS_TILES_W) int8 tile-type window around Mario
  'features' – 1-D float32 vector of hand-crafted features (fast for training)

Action space (Discrete 8):
  0  NOOP
  1  RIGHT
  2  LEFT
  3  JUMP
  4  RIGHT + JUMP
  5  LEFT  + JUMP
  6  RIGHT + RUN
  7  RIGHT + RUN + JUMP

Reward (per step):
  + progress_right * REWARD_PER_TILE_RIGHT   (only for new furthest x)
  - regression_left * |REWARD_PER_TILE_LEFT|
  + REWARD_KILL_ENEMY  on stomp
  + REWARD_COIN        on question block hit
  + REWARD_MUSHROOM    on Super Mushroom pickup (twice for Big Mario)
  + REWARD_DEATH       on death / falling in pit  (negative constant)
  + REWARD_WIN         on reaching end of level
  + REWARD_TIME_STEP   each step (small negative, encourages speed)

Info dict (always):
  step, mario_x, mario_y, mario_vx, mario_vy, on_ground,
  coins, score, kills, mario_state, total_reward, n_goombas

Info dict (episode end only, key 'episode'):
  total_reward, steps, coins, score, kills, max_x, won
────────────────────────────────────────────────────────────────
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    from .constants import (
        SCREEN_H, SCREEN_W, TILE_SIZE, FPS,
        OBS_TILES_W, OBS_TILES_H,
        MAX_STEPS_PER_EPISODE,
        PhysicsProfile, get_physics_profile,
    )
    from .entities import MarioState
    from .tilemap import TileMap, TileType, SOLID_TILES, parse_tilemap
    from .game_state import GameState
    from .renderer import Renderer
except ImportError:
    from constants import (
        SCREEN_H, SCREEN_W, TILE_SIZE, FPS,
        OBS_TILES_W, OBS_TILES_H,
        MAX_STEPS_PER_EPISODE,
        PhysicsProfile, get_physics_profile,
    )
    from entities import MarioState
    from tilemap import TileMap, TileType, SOLID_TILES, parse_tilemap
    from game_state import GameState
    from renderer import Renderer


# ── Action definitions ────────────────────────────────────────────────────────

ACTION_MAP: List[dict] = [
    {},                                            # 0 NOOP
    {'right': True},                               # 1 RIGHT
    {'left': True},                                # 2 LEFT
    {'jump': True},                                # 3 JUMP
    {'right': True, 'jump': True},                 # 4 RIGHT+JUMP
    {'left': True,  'jump': True},                 # 5 LEFT+JUMP
    {'right': True, 'run': True},                  # 6 RUN RIGHT
    {'right': True, 'run': True, 'jump': True},    # 7 RUN+JUMP RIGHT
]

N_ACTIONS = len(ACTION_MAP)
ACTION_MAP_EXTENDED: List[dict] = ACTION_MAP + [
    {'left': True, 'run': True},
    {'left': True, 'run': True, 'jump': True},
    {'run': True},
    {'run': True, 'jump': True},
    {'down': True},
]
N_ACTIONS_EXTENDED = len(ACTION_MAP_EXTENDED)
ACTION_SETS = {
    'default': ACTION_MAP,
    'extended': ACTION_MAP_EXTENDED,
}

# feature vector length (must match _make_feature_obs)
N_FEATURES = 2 + 2 + 1 + 1 + 1 + 1 + OBS_TILES_H * OBS_TILES_W + 4 * 5
N_FEATURES_LAYERS = 2 + 2 + 1 + 1 + 1 + 1 + OBS_TILES_H * OBS_TILES_W * 3 + 4 * 5
# mario(x,y) + vel(vx,vy) + on_ground + coins + kills + mario_state
# + local tile window
# + landing mask layer
# + collider mask layer
# + up to 5 nearest goomba (dx, dy, vx, exists)

# Solidity lookup indexed by TileType int value: _SOLID_LUT[tiles] -> bool array
_SOLID_LUT = np.zeros(max(TileType) + 1, dtype=bool)
_SOLID_LUT[[int(t) for t in SOLID_TILES]] = True

_MARIO_STATE_FEATURE = {
    MarioState.SMALL: 0.0, MarioState.BIG: 1.0, MarioState.DEAD: 2.0,
}


class MarioEnv(gym.Env):
    """
    Gymnasium environment wrapping the Mario game engine.

    Parameters
    ----------
    map_path : str
        Path to the comma-separated .txt tile map.
    obs_mode : str
        One of 'rgb', 'tiles', 'features'.
    render_mode : str | None
        'human'   – open a Pygame window
        'rgb_array' – headless; use env.render() to get numpy arrays
        None      – fully headless, no rendering
    fps : int
        Frames per second cap (only applied in 'human' mode).
    rgb_size : tuple[int, int] | None
        Optional (width, height) for 'rgb' observations, e.g. (84, 84).
        None keeps the native resolution. Does not affect render().
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        map_path: str,
        obs_mode: str = "rgb",
        render_mode: Optional[str] = None,
        fps: int = FPS,
        physics_profile: PhysicsProfile | str = "nes",
        action_set: str = "default",
        rgb_size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        assert obs_mode in ("rgb", "tiles", "features", "features_layers"), \
            f"obs_mode must be 'rgb', 'tiles', 'features', or 'features_layers'. Got: {obs_mode}"

        if rgb_size is not None:
            rgb_w, rgb_h = (int(v) for v in rgb_size)
            if rgb_w <= 0 or rgb_h <= 0:
                raise ValueError(f"rgb_size must be positive (width, height). Got: {rgb_size}")
            rgb_size = (rgb_w, rgb_h)

        self.obs_mode = obs_mode
        self.rgb_size = rgb_size
        self.render_mode = render_mode
        self.fps = fps
        self.physics_profile = get_physics_profile(physics_profile)
        try:
            self.action_map = ACTION_SETS[action_set]
        except KeyError as exc:
            raise ValueError(f"Unknown action set: {action_set!r}") from exc
        self.action_set = action_set

        # Load tilemap once; GameState clones it per episode
        self._load_tilemap(map_path)

        # Renderer (lazy init)
        self._renderer: Optional[Renderer] = None
        if render_mode in ("human", "rgb_array"):
            self._renderer = Renderer(headless=(render_mode == "rgb_array"))
        self._auto_render = render_mode == "human"

        # ── Spaces ────────────────────────────────────────────────────────────
        self.action_space = spaces.Discrete(len(self.action_map))

        if obs_mode == "rgb":
            obs_w, obs_h = rgb_size or (SCREEN_W, SCREEN_H)
            self.observation_space = spaces.Box(
                low=0, high=255,
                shape=(obs_h, obs_w, 3),
                dtype=np.uint8,
            )
        elif obs_mode == "tiles":
            self.observation_space = spaces.Box(
                low=0, high=len(TileType),
                shape=(OBS_TILES_H, OBS_TILES_W),
                dtype=np.int8,
            )
        elif obs_mode == "features_layers":
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(N_FEATURES_LAYERS,),
                dtype=np.float32,
            )
        else:  # features
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(N_FEATURES,),
                dtype=np.float32,
            )

        # Reusable scratch buffers for _make_feature_obs (which returns copies).
        # Both exist because the layout is chosen per call, not only by obs_mode.
        self._obs_buf = np.zeros(N_FEATURES, dtype=np.float32)
        self._obs_buf_layers = np.zeros(N_FEATURES_LAYERS, dtype=np.float32)

    def _load_tilemap(self, map_path: Any) -> None:
        self._tilemap_source = parse_tilemap(map_path)
        self._gs = GameState(
            tilemap_source=self._tilemap_source,
            physics_profile=self.physics_profile,
        )

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
        map_path: Optional[Any] = None,
    ) -> Tuple[np.ndarray, dict]:
        if map_path is not None:
            self._load_tilemap(map_path)
        super().reset(seed=seed)
        self._gs.reset()
        obs = self._make_obs()
        return obs, {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        acts = self.action_map[int(action)]
        return self.step_with_actions(acts)

    def step_with_actions(
        self, actions: Dict[str, bool]
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Step using a raw action dict (used by human controls/extensions)."""
        result = self._gs.step(actions)
        obs = self._make_obs()

        if self.render_mode == "human" and self._renderer and getattr(self, "_auto_render", True):
            self._renderer.draw(self._gs)
            self._renderer.flip(self.fps)

        return obs, result.reward, result.done, result.truncated, result.info

    def set_auto_render(self, enabled: bool) -> None:
        """Enable or disable automatic rendering inside step()."""
        self._auto_render = bool(enabled)

    def set_hud_extra_line(self, text: str) -> None:
        """Set optional extra HUD text when rendering in human/rgb modes."""
        if self._renderer is None:
            return
        self._renderer.set_hud_extra_line(text)

    def set_overlay_box_lines(self, lines: List[str]) -> None:
        """Set top-right in-game overlay box lines for quick status visibility."""
        if self._renderer is None:
            return
        self._renderer.set_overlay_box_lines(lines)

    def set_overlay_alert(self, alert: bool) -> None:
        """Highlight the overlay box, e.g. when the time is running out."""
        if self._renderer is not None:
            self._renderer.set_overlay_alert(alert)

    def set_pipe_effect(self, effect: Optional[Tuple[float, float, List[str]]]) -> None:
        """Set the pipe-travel effect of the displayed frame (see ``Renderer``)."""
        if self._renderer is not None:
            self._renderer.set_pipe_effect(effect)

    def render(self) -> Optional[np.ndarray]:
        """
        Returns an RGB array when render_mode == 'rgb_array',
        or None for 'human' / headless modes.
        """
        if self._renderer is None:
            return None
        if not self._renderer._initialised:
            self._renderer.init()
        self._renderer.draw(self._gs)
        if self.render_mode == "human":
            self._renderer.flip(self.fps)
            return None
        return self._renderer.get_rgb_array()

    def close(self) -> None:
        if self._renderer:
            self._renderer.close()

    # ── Observation builders ─────────────────────────────────────────────────

    def _make_obs(self) -> np.ndarray:
        if self.obs_mode == "rgb":
            return self._make_rgb_obs()
        elif self.obs_mode == "tiles":
            return self._make_tile_obs()
        elif self.obs_mode == "features_layers":
            return self._make_feature_obs(include_structural_layers=True)
        else:
            return self._make_feature_obs()

    def _make_rgb_obs(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = Renderer(headless=True)
        if not self._renderer._initialised:
            self._renderer.init()
        return self._renderer.get_observation_array(self._gs, target_size=self.rgb_size)

    def _window_left(self) -> int:
        """Map column of the tile window's first column (negative near the level start)."""
        return int(self._gs.mario.cx // TILE_SIZE) - OBS_TILES_W // 2

    def _tile_window(self, n_rows: int = OBS_TILES_H) -> np.ndarray:
        """
        Copy the n_rows × OBS_TILES_W int8 tile window centred on Mario: the tile
        under his centre is always cell [OBS_TILES_H // 2, OBS_TILES_W // 2],
        wherever the camera is.

        Out-of-bounds cells are GROUND at or below the bottom of the map and AIR (0)
        above it, like TileMap.get(). Columns past either side repeat the edge column,
        because AIR there would look like a pit next to the goal.
        """
        gs = self._gs
        tm = gs.tilemap
        top = int(gs.mario.cy // TILE_SIZE) - OBS_TILES_H // 2
        left = self._window_left()

        window = np.zeros((n_rows, OBS_TILES_W), dtype=np.int8)
        r0, r1 = max(top, 0), min(top + n_rows, tm.height)
        c0, c1 = max(left, 0), min(left + OBS_TILES_W, tm.width)
        if r0 < r1 and c0 < c1:
            window[r0 - top:r1 - top, c0 - left:c1 - left] = tm.tiles[r0:r1, c0:c1]
            window[:, :c0 - left] = window[:, c0 - left, None]
            window[:, c1 - left:] = window[:, c1 - left - 1, None]
        window[max(tm.height - top, 0):] = TileType.GROUND
        return window

    def _make_tile_obs(self) -> np.ndarray:
        """
        Build a OBS_TILES_H × OBS_TILES_W int8 grid centred on Mario.
        See _tile_window for out-of-bounds tiles.
        Enemy positions are encoded as a special value (len(TileType)).
        """
        gs = self._gs
        mario = gs.mario
        mario_row = int(mario.cy // TILE_SIZE)
        start_col = self._window_left()
        half_h = OBS_TILES_H // 2

        grid = self._tile_window()

        # Overlay dynamic enemies using the existing enemy observation value.
        ENEMY_TILE_VAL = int8_clamp(len(TileType))
        enemies = [
            enemy
            for enemy in (
                *gs.goombas, *gs.koopas, *gs.piranha_plants, *gs.bullet_bills
            )
            if enemy.is_alive()
        ]
        for enemy in enemies:
            ec = int(enemy.cx / TILE_SIZE)
            er = int(enemy.cy / TILE_SIZE)
            ri = er - (mario_row - half_h)
            ci = ec - start_col
            if 0 <= ri < OBS_TILES_H and 0 <= ci < OBS_TILES_W:
                grid[ri, ci] = ENEMY_TILE_VAL

        return grid

    def _make_feature_obs(self, include_structural_layers: bool = False) -> np.ndarray:
        """
        Build a compact float32 feature vector.

        Layout:
          [0]  mario_x / map_pixel_width        (normalised 0-1)
          [1]  mario_y / map_pixel_height        (normalised 0-1)
          [2]  mario_vx / MARIO_RUN_SPEED        (clamped -1..1)
          [3]  mario_vy / MAX_FALL_SPEED         (clamped -1..1)
          [4]  on_ground                         (0 or 1)
          [5]  coins / 100                       (normalised)
          [6]  kills / 50
          [7]  mario_state_encoded               (0=SMALL,1=BIG,2=DEAD)
          [8 .. 8+H*W-1]  flattened tile window  (int8 → float, /N_TILES)
          [.. .. ..] optional structural layers for world description:
             landing mask and collider mask around Mario
          last 20:  up to 5 nearest enemies
                    per enemy: [exists, dx/screen_w, dy/screen_h, horizontal direction]
        """
        gs = self._gs
        mario = gs.mario
        tm = gs.tilemap
        run_speed = gs.physics_profile.run_speed
        max_fall_speed = gs.physics_profile.max_fall_speed

        pw = tm.pixel_width or 1
        ph = tm.pixel_height or 1
        n_tiles = max(1, len(TileType))

        buf = self._obs_buf_layers if include_structural_layers else self._obs_buf
        buf[0] = mario.x / pw
        buf[1] = mario.y / ph
        buf[2] = min(max(mario.vx / run_speed, -1.0), 1.0)
        buf[3] = min(max(mario.vy / max_fall_speed, -1.0), 1.0)
        buf[4] = float(mario.on_ground)
        buf[5] = mario.coins / 100.0
        buf[6] = mario.kills / 50.0
        buf[7] = _MARIO_STATE_FEATURE[mario.state]
        pos = 8

        # tile window
        n_cells = OBS_TILES_H * OBS_TILES_W
        tile_feats = buf[pos:pos + n_cells]
        tile_feats[:] = self._make_tile_obs().ravel()
        tile_feats /= n_tiles
        pos += n_cells

        if include_structural_layers:
            buf[pos:pos + n_cells] = self._make_landing_mask().ravel()
            pos += n_cells
            buf[pos:pos + n_cells] = self._make_collider_mask().ravel()
            pos += n_cells

        # nearest 5 dynamic enemies
        alive = [
            enemy
            for enemy in (
                *gs.goombas, *gs.koopas, *gs.piranha_plants, *gs.bullet_bills
            )
            if enemy.is_alive()
        ]
        alive.sort(key=lambda g: abs(g.cx - mario.cx))
        buf[pos:] = 0.0  # clear enemy slots left over from the previous call
        for g in alive[:5]:
            buf[pos] = 1.0
            buf[pos + 1] = (g.cx - mario.cx) / SCREEN_W
            buf[pos + 2] = (g.cy - mario.cy) / SCREEN_H
            buf[pos + 3] = 1.0 if getattr(g, 'vx', 0.0) > 0 else -1.0
            pos += 4

        return buf.copy()

    def _make_landing_mask(self) -> np.ndarray:
        """Return a dense landing surface mask in Mario's local tile window."""
        # One extra row so every window cell can see the tile beneath it.
        tiles = self._tile_window(OBS_TILES_H + 1)
        landing = (tiles[:-1] == TileType.AIR) & _SOLID_LUT[tiles[1:]]
        return landing.astype(np.float32)

    def _make_collider_mask(self) -> np.ndarray:
        """Return a binary collider mask for solid terrain in Mario's local tile window."""
        return _SOLID_LUT[self._tile_window()].astype(np.float32)

    # ── Utility ───────────────────────────────────────────────────────────────

    @property
    def game_state(self) -> GameState:
        """Direct access to the underlying game state (read/write)."""
        return self._gs

    @staticmethod
    def action_meanings() -> List[str]:
        return [
            "NOOP",
            "RIGHT",
            "LEFT",
            "JUMP",
            "RIGHT_JUMP",
            "LEFT_JUMP",
            "RUN_RIGHT",
            "RUN_RIGHT_JUMP",
        ]


def int8_clamp(v: int) -> int:
    return max(-128, min(127, v))
