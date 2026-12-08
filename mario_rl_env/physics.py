"""
physics.py – AABB collision detection and entity movement.

Per-axis separation avoids corner-sliding artefacts:
  1. Apply gravity to vy.
  2. Move entity along X; resolve X collisions.
  3. Move entity along Y; resolve Y collisions.

All coordinates are in pixel-space (float).
Tile coordinates are (col, row) integers.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional

try:
    from .constants import (
        TILE_SIZE,
        PhysicsProfile, get_physics_profile,
    )
    from .tilemap import TileMap, TileType
    from .entities import Mario, Goomba, MarioState, GoombaState
except ImportError:
    from constants import (
        TILE_SIZE,
        PhysicsProfile, get_physics_profile,
    )
    from tilemap import TileMap, TileType
    from entities import Mario, Goomba, MarioState, GoombaState


# ── Rect helpers ──────────────────────────────────────────────────────────────

def _overlaps(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) -> bool:
    """AABB overlap test."""
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _tiles_for_rect(x: float, y: float, w: int, h: int):
    """Yield (col, row) tile indices under the given AABB."""
    # Use a tiny epsilon instead of subtracting a full pixel so contact at
    # tile boundaries remains stable with sub-pixel velocities.
    eps = 1e-6
    col_lo = int(math.floor(x / TILE_SIZE))
    col_hi = int(math.floor((x + w - eps) / TILE_SIZE))
    row_lo = int(math.floor(y / TILE_SIZE))
    row_hi = int(math.floor((y + h - eps) / TILE_SIZE))
    for row in range(row_lo, row_hi + 1):
        for col in range(col_lo, col_hi + 1):
            yield col, row


# ── Mario movement ─────────────────────────────────────────────────────────────

def _approach(value: float, target: float, max_delta: float) -> float:
    if value < target:
        return min(value + max_delta, target)
    if value > target:
        return max(value - max_delta, target)
    return target


def move_mario(
    mario: Mario,
    tilemap: TileMap,
    actions: dict,
    profile: PhysicsProfile | str | None = None,
    cam_x: float = 0.0,
) -> dict:
    """
    Apply one physics frame to *mario* given a dict of active actions:
        actions = {
            'left':  bool,
            'right': bool,
            'jump':  bool,
            'run':   bool,
        }

    Returns an *events* dict:
        {
            'coin':       bool,   # hit a question block
            'brick_broken': bool,
            'fell_pit':   bool,   # fell below tilemap
            'pipe_entry': Optional[str],  # 'red' | 'blue' | None
        }
    """
    physics = get_physics_profile(profile)
    events = {
        'coin': False, 'brick_broken': False, 'fell_pit': False,
        'pipe_entry': None, 'bumped_block': None, 'landed': False,
        'pre_move_bottom': mario.y + mario.h, 'pre_move_vy': mario.vy,
    }

    if mario.state == MarioState.DEAD:
        # dead Mario: just fall through the world
        mario.vy = min(mario.vy + physics.gravity, physics.max_fall_speed)
        mario.y += mario.vy
        return events

    pipe_actions = actions
    if mario.pipe_lock_frames > 0:
        mario.pipe_lock_frames -= 1
        actions = {}

    jump_pressed = bool(actions.get('jump'))
    run_pressed = bool(actions.get('run'))
    jump_started = False
    was_grounded = mario.on_ground
    if physics.name == 'legacy':
        if jump_pressed:
            mario.jump_buffer = physics.jump_buffer_frames
        elif mario.jump_buffer > 0:
            mario.jump_buffer -= 1

        if mario.on_ground:
            mario.coyote_time = physics.coyote_frames
        if mario.jump_buffer > 0 and (mario.on_ground or mario.coyote_time > 0):
            jump_started = True
            mario.jump_buffer = 0
            mario.coyote_time = 0
        if not mario.on_ground and mario.coyote_time > 0:
            mario.coyote_time -= 1
    else:
        jump_started = jump_pressed and not mario.previous_jump and mario.on_ground
        mario.jump_buffer = 0
        mario.coyote_time = 0

    mario.previous_jump = bool(pipe_actions.get('jump'))

    mario.running = (
        run_pressed
        if mario.on_ground or jump_started or physics.name == 'legacy'
        else mario.running
    )
    move_left = bool(actions.get('left'))
    move_right = bool(actions.get('right'))
    speed = physics.run_speed if mario.running else physics.walk_speed

    if jump_started:
        takeoff_speed = abs(mario.vx)
        for threshold, jump_vy, jump_gravity, fall_gravity in physics.jump_tiers:
            if takeoff_speed < threshold:
                mario.vy = jump_vy
                mario.jump_gravity = jump_gravity
                mario.fall_gravity = fall_gravity
                break
        mario.jump_speed_cap = physics.run_speed if run_pressed else physics.walk_speed
        mario.on_ground = False

    # ── horizontal input ──────────────────────────────────────────────────
    if move_right and not move_left:
        mario.facing_right = True
        target_vx = speed
    elif move_left and not move_right:
        mario.facing_right = False
        target_vx = -speed
    else:
        target_vx = 0.0

    if target_vx == 0.0:
        friction = physics.ground_friction if mario.on_ground else physics.air_friction
        if physics.name == 'legacy' or mario.on_ground:
            mario.vx = _approach(mario.vx, 0.0, friction)
    else:
        if physics.name == 'legacy':
            accel_rate = physics.run_accel if mario.running else physics.walk_accel
            if not mario.on_ground:
                accel_rate *= 0.7
            mario.vx = _approach(mario.vx, target_vx, accel_rate)
        else:
            if not mario.on_ground and mario.jump_speed_cap > 0:
                speed = mario.jump_speed_cap
                target_vx = speed if move_right and not move_left else -speed
            accel_rate = physics.run_accel if mario.running else physics.walk_accel
            if mario.vx * target_vx < 0:
                mario.vx = _approach(mario.vx, 0.0, physics.skid_deceleration)
            else:
                mario.vx = _approach(mario.vx, target_vx, accel_rate)

    # ── gravity ───────────────────────────────────────────────────────────
    if physics.name == 'legacy':
        gravity = physics.gravity
    elif mario.vy < 0 and jump_pressed:
        gravity = mario.jump_gravity or physics.gravity
    else:
        gravity = mario.fall_gravity or physics.gravity
    mario.vy = min(mario.vy + gravity, physics.max_fall_speed)

    # ── invincibility timer ───────────────────────────────────────────────
    if mario.invincible_frames > 0:
        mario.invincible_frames -= 1
    if mario.stomp_grace_frames > 0:
        mario.stomp_grace_frames -= 1
    pre_move_bottom = mario.y + mario.h
    pre_move_vy = mario.vy

    # ── X movement ────────────────────────────────────────────────────────
    mario.x += mario.vx
    # clamp to left world boundary
    if mario.x < cam_x:
        mario.x = float(cam_x)
        mario.vx = 0.0

    _resolve_x(mario, tilemap)
    if mario.x < cam_x:
        mario.x = float(cam_x)
        mario.vx = 0.0

    # ── Y movement ────────────────────────────────────────────────────────
    mario.on_ground = False
    mario.y += mario.vy
    coin, brick, bumped_block = _resolve_y(mario, tilemap)
    events['coin'] = coin or _collect_overlapping_coins(mario, tilemap)
    events['brick_broken'] = brick
    events['bumped_block'] = bumped_block
    events['pre_move_bottom'] = pre_move_bottom
    events['pre_move_vy'] = pre_move_vy
    events['landed'] = not was_grounded and mario.on_ground
    events['pipe_entry'] = _detect_pipe_entry(mario, tilemap, pipe_actions)
    if events['pipe_entry']:
        mario.pipe_lock_frames = 18

    # ── pit detection ─────────────────────────────────────────────────────
    if mario.y > tilemap.pixel_height-TILE_SIZE:
        events['fell_pit'] = True

    return events


def _collect_overlapping_coins(mario: Mario, tilemap: TileMap) -> bool:
    """Collect any passable coin tiles overlapped by Mario this frame."""
    collected = False
    for col, row in _tiles_for_rect(mario.x, mario.y, mario.w, mario.h):
        collected = tilemap.collect_coin(col, row) or collected
    return collected


def _detect_pipe_entry(mario: Mario, tilemap: TileMap, actions: dict) -> Optional[str]:
    """Return pipe color when crouching on an entry pipe top, else None."""
    down = bool(actions.get('down'))
    new_down_press = down and not mario.previous_down
    mario.previous_down = down
    if not down:
        mario.pipe_entry_latched = False
    if not new_down_press or mario.pipe_entry_latched:
        return None
    if not mario.on_ground:
        return None

    foot_row = int((mario.y + mario.h) // TILE_SIZE)
    left_col = int(math.floor((mario.cx - TILE_SIZE / 2) / TILE_SIZE))
    center_x = (left_col + 1) * TILE_SIZE
    if abs(mario.cx - center_x) > TILE_SIZE * 0.25:
        return None
    left_type = tilemap.get(left_col, foot_row)
    right_type = tilemap.get(left_col + 1, foot_row)
    if left_type == TileType.PIPE_RED_TOP_LEFT and right_type == TileType.PIPE_RED_TOP_RIGHT:
        mario.pipe_entry_latched = True
        return 'red'
    if left_type == TileType.PIPE_BLUE_TOP_LEFT and right_type == TileType.PIPE_BLUE_TOP_RIGHT:
        mario.pipe_entry_latched = True
        return 'blue'
    return None


def _resolve_x(mario: Mario, tilemap: TileMap) -> None:
    """Push mario out of solid tiles along X axis."""
    for col, row in _tiles_for_rect(mario.x, mario.y, mario.w, mario.h):
        if tilemap.is_solid(col, row):
            tile_x1 = col * TILE_SIZE
            tile_x2 = tile_x1 + TILE_SIZE
            # overlap? push out
            if mario.x + mario.w > tile_x1 and mario.x < tile_x2:
                if mario.vx > 0:
                    mario.x = tile_x1 - mario.w
                elif mario.vx < 0:
                    mario.x = tile_x2
                mario.vx = 0.0


def _resolve_y(
    mario: Mario, tilemap: TileMap
) -> Tuple[bool, bool, Optional[Tuple[int, int]]]:
    """Push mario out of solid tiles along Y axis.
    Returns (coin_awarded, brick_broken, bumped_block)."""
    coin = False
    brick = False
    bumped_block = None
    if mario.vy > 0:
        for col, row in _tiles_for_rect(mario.x, mario.y, mario.w, mario.h):
            if tilemap.is_solid(col, row):
                tile_y1 = row * TILE_SIZE
                if mario.y + mario.h > tile_y1 and mario.y < tile_y1 + TILE_SIZE:
                    mario.y = tile_y1 - mario.h
                    mario.vy = 0.0
                    mario.on_ground = True
                    break
    elif mario.vy < 0:
        center_col = int((mario.x + mario.w / 2) // TILE_SIZE)
        row_lo = int(math.floor(mario.y / TILE_SIZE))
        row_hi = int(math.floor((mario.y + mario.h - 1e-6) / TILE_SIZE))
        for row in range(row_lo, row_hi + 1):
            if not tilemap.is_solid(center_col, row):
                continue
            tile_y1 = row * TILE_SIZE
            tile_y2 = tile_y1 + TILE_SIZE
            if mario.y + mario.h <= tile_y1 or mario.y >= tile_y2:
                continue
            mario.y = tile_y2
            mario.vy = 0.0
            tile = tilemap.get(center_col, row)
            if tile == TileType.QUESTION:
                coin = tilemap.hit_block(center_col, row)
                if coin:
                    bumped_block = (center_col, row)
            elif tile == TileType.BRICK:
                bumped_block = (center_col, row)
                if mario.state == MarioState.BIG:
                    brick = tilemap.break_brick(center_col, row)
            break
    return coin, brick, bumped_block


# ── Goomba movement ───────────────────────────────────────────────────────────

def move_goomba(
    goomba: Goomba,
    tilemap: TileMap,
    profile: PhysicsProfile | str | None = None,
) -> None:
    """Apply one frame of movement to *goomba*."""
    physics = get_physics_profile(profile)
    if goomba.state == GoombaState.DEAD:
        return
    if goomba.state == GoombaState.SQUISHED:
        goomba.squish_timer -= 1
        if goomba.squish_timer <= 0:
            goomba.state = GoombaState.DEAD
        return

    # gravity
    goomba.vy = min(goomba.vy + physics.gravity, physics.max_fall_speed)

    # horizontal
    goomba.x += goomba.vx
    _resolve_goomba_x(goomba, tilemap, physics.goomba_speed)

    # vertical
    goomba.on_ground = False
    goomba.y += goomba.vy

    # TileMap treats rows below the map as solid to keep Mario bounded.
    # For enemies, falling below the map should be a pit death instead.
    if goomba.y + goomba.h > tilemap.pixel_height:
        goomba.state = GoombaState.DEAD
        return

    _resolve_goomba_y(goomba, tilemap)

    # fall off world = permanent death
    if goomba.y > tilemap.pixel_height + 64:
        goomba.state = GoombaState.DEAD


def _resolve_goomba_x(goomba: Goomba, tilemap: TileMap, goomba_speed: float) -> None:
    for col, row in _tiles_for_rect(goomba.x, goomba.y, goomba.w, goomba.h):
        if tilemap.is_solid(col, row):
            tile_x1 = col * TILE_SIZE
            tile_x2 = tile_x1 + TILE_SIZE
            if goomba.x + goomba.w > tile_x1 and goomba.x < tile_x2:
                if goomba.vx > 0:
                    goomba.x = tile_x1 - goomba.w
                    goomba.vx = -goomba_speed
                elif goomba.vx < 0:
                    goomba.x = tile_x2
                    goomba.vx = goomba_speed


def _resolve_goomba_y(goomba: Goomba, tilemap: TileMap) -> None:
    for col, row in _tiles_for_rect(goomba.x, goomba.y, goomba.w, goomba.h):
        if tilemap.is_solid(col, row):
            tile_y1 = row * TILE_SIZE
            tile_y2 = tile_y1 + TILE_SIZE
            if goomba.y + goomba.h > tile_y1 and goomba.y < tile_y2:
                if goomba.vy >= 0:
                    goomba.y = tile_y1 - goomba.h
                    goomba.vy = 0.0
                    goomba.on_ground = True
                elif goomba.vy < 0:
                    goomba.y = tile_y2
                    goomba.vy = 0.0


# ── Collision helpers ─────────────────────────────────────────────────────────

def check_mario_goomba(
    mario: Mario,
    goomba: Goomba,
    pre_move_bottom: Optional[float] = None,
    pre_move_vy: Optional[float] = None,
) -> Optional[str]:
    """
    Returns:
        'stomp'  – Mario jumped on top of Goomba
        'hit'    – Side/bottom collision (Mario takes damage)
        None     – No collision
    """
    if not goomba.is_alive():
        return None

    ml, mt, mr, mb = mario.rect()
    gl, gt, gr, gb = goomba.rect()

    if not _overlaps(ml, mt, mr, mb, gl, gt, gr, gb):
        return None

    if pre_move_bottom is None:
        pre_move_bottom = mb - mario.vy
    if pre_move_vy is None:
        pre_move_vy = mario.vy
    if pre_move_vy > 0 and pre_move_bottom <= gt + goomba.h * 0.4:
        return 'stomp'

    if mario.invincible_frames > 0 or mario.stomp_grace_frames > 0:
        return None

    return 'hit'
