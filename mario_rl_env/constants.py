"""
constants.py – All tuneable parameters for the Mario RL environment.
Edit here to adjust physics, screen size, rewards, etc.
"""

from dataclasses import dataclass
from math import inf
from typing import Tuple

# ── Tile geometry ──────────────────────────────────────────────────────────────
TILE_SIZE: int = 64          # pixels per tile (must match your renderer scale)
TILE_SIZE_F: float = float(TILE_SIZE)

# ── Screen / viewport ─────────────────────────────────────────────────────────
SCREEN_TILES_W: int = 26     # tiles visible horizontally
SCREEN_TILES_H: int = 14     # tiles visible vertically  (== map height)
SCREEN_W: int = TILE_SIZE * SCREEN_TILES_W   # 512 px
SCREEN_H: int = TILE_SIZE * SCREEN_TILES_H   # 448 px

# ── Simulation ─────────────────────────────────────────────────────────────────
FPS: int = 60
MAX_STEPS_PER_EPISODE: int = 500000   # truncation limit
HORIZONTAL_STUCK_STEPS: int = 1000    # stop after this many frames without new rightward progress

# ── Agents ────────────────────────────────────────────────────────────────────
# Registered agents that learn from rgb observations and share the Torch DQN pipeline
# (train-classic, resume files, checkpoint comparison). Kept here so the CLIs can list
# them without importing torch.
PIXEL_DQN_AGENTS: Tuple[str, ...] = ("torch_dqn", "cnn_ddqn_dueling")
# Linear function approximation on features_layers; shares train-classic, not the DQN settings.
LINEAR_FA_AGENTS: Tuple[str, ...] = ("linear_sarsa_fa",)
# Q-table over the compact state of tabular_features; also reads features_layers.
TABULAR_AGENTS: Tuple[str, ...] = ("tabular_q",)
BENCHMARK_AGENTS: Tuple[str, ...] = PIXEL_DQN_AGENTS + LINEAR_FA_AGENTS + TABULAR_AGENTS
# Agents that work with one observation mode only.
REQUIRED_OBS_MODE = {
    **{name: "rgb" for name in PIXEL_DQN_AGENTS},
    **{name: "features_layers" for name in LINEAR_FA_AGENTS + TABULAR_AGENTS},
}

# ── Physics ───────────────────────────────────────────────────────────────────
_K: float = TILE_SIZE_F / 16.0


@dataclass(frozen=True)
class PhysicsProfile:
    """Physics constants in project pixels/frame; NES source values scale by TILE_SIZE / 16."""

    name: str
    walk_speed: float
    run_speed: float
    walk_accel: float
    run_accel: float
    ground_friction: float
    skid_deceleration: float
    air_friction: float
    gravity: float
    max_fall_speed: float
    jump_buffer_frames: int
    coyote_frames: int
    invincibility_frames: int
    stomp_grace_frames: int
    jump_tiers: Tuple[Tuple[float, float, float, float], ...]
    bounce_vy: float
    goomba_speed: float


NES_PHYSICS_PROFILE = PhysicsProfile(
    name="nes",
    walk_speed=1.5 * _K,
    run_speed=2.5 * _K,
    walk_accel=0.11 * _K,
    run_accel=0.17 * _K,
    ground_friction=0.051 * _K,
    skid_deceleration=0.7 * _K,  # Cancels the 2.5-unit run cap in four frames.
    air_friction=0.0,
    gravity=0.125 * _K,
    max_fall_speed=4.0 * _K,
    jump_buffer_frames=0,
    coyote_frames=0,
    invincibility_frames=60,
    stomp_grace_frames=0,
    jump_tiers=(
        # Offset the first-frame gravity step so the held low-speed apex is 4 tiles.
        (1.0 * _K, -4.07 * _K, 0.125 * _K, 0.4375 * _K),
        (1.5625 * _K, -4.0 * _K, 0.1171875 * _K, 0.375 * _K),
        (inf, -5.0 * _K, 0.15625 * _K, 0.5625 * _K),
    ),
    bounce_vy=-4.0 * _K,
    goomba_speed=0.5 * _K,
)

# Preserve the original engine's constants and input quirks for old experiments.
LEGACY_PHYSICS_PROFILE = PhysicsProfile(
    name="legacy",
    walk_speed=0.078 * TILE_SIZE_F,
    run_speed=0.141 * TILE_SIZE_F,
    walk_accel=0.032 * TILE_SIZE_F,
    run_accel=0.046 * TILE_SIZE_F,
    ground_friction=0.055 * TILE_SIZE_F,
    skid_deceleration=0.055 * TILE_SIZE_F,
    air_friction=0.012 * TILE_SIZE_F,
    gravity=0.0156 * TILE_SIZE_F,
    max_fall_speed=0.375 * TILE_SIZE_F,
    jump_buffer_frames=6,
    coyote_frames=6,
    invincibility_frames=90,
    stomp_grace_frames=8,
    jump_tiers=((inf, -0.391 * TILE_SIZE_F, 0.0156 * TILE_SIZE_F, 0.0156 * TILE_SIZE_F),),
    bounce_vy=-0.219 * TILE_SIZE_F,
    goomba_speed=0.0375 * TILE_SIZE_F,
)

DEFAULT_PHYSICS_PROFILE = NES_PHYSICS_PROFILE

PHYSICS_PROFILES = {
    "nes": NES_PHYSICS_PROFILE,
    "legacy": LEGACY_PHYSICS_PROFILE,
}


def get_physics_profile(profile: PhysicsProfile | str | None = None) -> PhysicsProfile:
    if profile is None:
        return DEFAULT_PHYSICS_PROFILE
    if isinstance(profile, PhysicsProfile):
        return profile
    try:
        return PHYSICS_PROFILES[profile]
    except KeyError as exc:
        raise ValueError(f"Unknown physics profile: {profile!r}") from exc


GRAVITY: float          = 0.125 * _K
MAX_FALL_SPEED: float   = 4.0 * _K
MARIO_WALK_SPEED: float = 1.5 * _K
MARIO_RUN_SPEED: float  = 2.5 * _K
MARIO_WALK_ACCEL: float = 0.037 * _K
MARIO_RUN_ACCEL: float  = 0.056 * _K
MARIO_FRICTION: float   = 0.051 * _K
MARIO_JUMP_VY: float    = -4.0 * _K
MARIO_JUMP_BUFFER_FRAMES: int = 6
MARIO_COYOTE_FRAMES: int = 6
BOUNCE_VY: float        = -4.0 * _K
GOOMBA_SPEED: float     = 0.5 * _K

# ── Mario hitbox (fraction of tile) ──────────────────────────────────────────
MARIO_W: int = int(TILE_SIZE * 0.75)   # 24 px
MARIO_H: int = int(TILE_SIZE * 0.90)   # 28 px  (small mario)
MARIO_H_BIG: int = int(TILE_SIZE * 1.85)  # 59 px  (big mario – two tiles tall)
MUSHROOM_W: int = int(TILE_SIZE * 0.75)
MUSHROOM_H: int = int(TILE_SIZE * 0.75)

# ── Goomba hitbox ──────────────────────────────────────────────────────────────
GOOMBA_W: int = int(TILE_SIZE * 0.85)   # 27 px
GOOMBA_H: int = int(TILE_SIZE * 0.85)   # 27 px
KOOPA_W: int = int(TILE_SIZE * 0.85)
KOOPA_H: int = int(TILE_SIZE * 0.95)
PIRANHA_W: int = int(TILE_SIZE * 0.75)
PIRANHA_H: int = TILE_SIZE
BULLET_BILL_W: int = int(TILE_SIZE * 0.7)
BULLET_BILL_H: int = int(TILE_SIZE * 0.55)

KOOPA_FLY_AMPLITUDE: float = TILE_SIZE * 0.75
KOOPA_FLY_SPEED: float = 0.08
PIRANHA_SPEED: float = TILE_SIZE / 32
BULLET_BILL_SPEED: float = TILE_SIZE / 16
BULLET_BILL_COOLDOWN: int = 90
KOOPA_SHELL_SPEED: float = 3.5 * _K
KOOPA_SHELL_REANIMATION_FRAMES: int = FPS * 6
KOOPA_SHELL_WARNING_FRAMES: int = FPS
KOOPA_SHELL_GRACE_FRAMES: int = FPS // 8

# ── Rewards ───────────────────────────────────────────────────────────────────
REWARD_PER_TILE_RIGHT: float =  1.0     # reward for each tile advanced right
REWARD_PER_TILE_LEFT:  float = -0.5     # penalty for moving backwards
REWARD_KILL_ENEMY:     float =  5.0
REWARD_COIN:           float =  2.0
REWARD_MUSHROOM:       float = 10.0
REWARD_DEATH:          float = -15.0
REWARD_WIN:            float =  100.0   # reach end of level
REWARD_TIME_STEP:      float = -0.01    # tiny per-step time penalty

# ── Observation tile window (for 'tiles' obs mode) ────────────────────────────
OBS_TILES_W: int = 16    # width of tile window centred on Mario
OBS_TILES_H: int = 14    # height of tile window

# ── Colours (RGB) ─────────────────────────────────────────────────────────────
COL_SKY       = (75, 195, 255)
COL_GROUND    = (140,  80,  20)
COL_BRICK     = (180, 100,  30)
COL_QUESTION  = (250, 200,   0)
COL_QUESTION_USED = (140, 100, 70)
COL_COIN      = (252, 220,  40)
COL_MUSHROOM  = (220,  35,  35)
COL_PIPE_DARK = ( 10, 130,  20)
COL_PIPE_LITE = ( 50, 200,  60)
COL_PIPE_RED_DARK = (180, 30, 30)
COL_PIPE_RED_LITE = (220, 70, 70)
COL_PIPE_BLUE_DARK = (25, 70, 170)
COL_PIPE_BLUE_LITE = (65, 125, 235)
COL_MARIO     = (220,  50,  20)
COL_MARIO_HAT = (200,  30,   0)
COL_MARIO_BIG = (200, 130,  60)
COL_GOOMBA    = (120,  70,  10)
COL_GOOMBA_DEAD = (100, 50, 5)
COL_HUD_BG    = (  0,   0,   0)
COL_WHITE     = (255, 255, 255)
COL_YELLOW    = (255, 230,   0)
COL_RED       = (230,  30,  10)
