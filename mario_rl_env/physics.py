"""
physics.py – AABB collision detection and entity movement.

Per-axis separation avoids corner-snags:
  1. Apply gravity to vy.
  2. Resolve the axis with the larger displacement first (vertical on ties).
  3. Resolve the other axis, validating that the overlap increased along it.

All coordinates are in pixel-space (float).
Tile coordinates are (col, row) integers.
"""

from __future__ import annotations
import math
from math import floor
from typing import List, Optional, Tuple

try:
    from .constants import (
        TILE_SIZE, MARIO_H_BIG,
        KOOPA_FLY_AMPLITUDE, KOOPA_FLY_SPEED, PIRANHA_SPEED,
        PhysicsProfile, get_physics_profile,
    )
    from .tilemap import TileMap, TileType
    from .entities import (
        Mario, Goomba, Mushroom, Koopa, KoopaState, PiranhaPlant,
        BulletBill, MarioState, GoombaState,
    )
except ImportError:
    from constants import (
        TILE_SIZE, MARIO_H_BIG,
        KOOPA_FLY_AMPLITUDE, KOOPA_FLY_SPEED, PIRANHA_SPEED,
        PhysicsProfile, get_physics_profile,
    )
    from tilemap import TileMap, TileType
    from entities import (
        Mario, Goomba, Mushroom, Koopa, KoopaState, PiranhaPlant,
        BulletBill, MarioState, GoombaState,
    )


# ── Rect helpers ──────────────────────────────────────────────────────────────

def _overlaps(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) -> bool:
    """AABB overlap test."""
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _tiles_for_rect(x: float, y: float, w: int, h: int) -> List[Tuple[int, int]]:
    """Return the (col, row) tile indices under the given AABB, row by row."""
    # Use a tiny epsilon instead of subtracting a full pixel so contact at
    # tile boundaries remains stable with sub-pixel velocities.
    eps = 1e-6
    cols = range(floor(x / TILE_SIZE), floor((x + w - eps) / TILE_SIZE) + 1)
    rows = range(floor(y / TILE_SIZE), floor((y + h - eps) / TILE_SIZE) + 1)
    return [(col, row) for row in rows for col in cols]


def _solid_tiles_for_rect(
    tilemap: TileMap, x: float, y: float, w: int, h: int
) -> List[Tuple[int, int]]:
    """Return only the solid tiles under the given AABB, row by row."""
    is_solid = tilemap.is_solid
    return [tile for tile in _tiles_for_rect(x, y, w, h) if is_solid(*tile)]


def try_grow_mario(mario: Mario, tilemap: TileMap) -> bool:
    """Grow Mario while keeping his feet fixed, but only when the space is clear."""
    if mario.state != MarioState.SMALL:
        mario.pending_growth = False
        return mario.state == MarioState.BIG

    new_y = mario.y + mario.h - MARIO_H_BIG
    if any(
        tilemap.is_solid(col, row)
        for col, row in _tiles_for_rect(mario.x, new_y, mario.w, MARIO_H_BIG)
    ):
        mario.pending_growth = True
        return False

    mario.state = MarioState.BIG
    mario.y = new_y
    mario.pending_growth = False
    return True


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
            'down':  bool,
        }

    Returns an *events* dict:
        {
            'coin':       bool,   # hit a question block
            'brick_broken': bool,
            'fell_pit':   bool,   # fell below tilemap
            'hit_normal': Optional[Tuple[int, int]],  # normal pointing out of a tile
            'mushroom_block': Optional[Tuple[int, int]],
            'pipe_entry': Optional[str],  # 'red' | 'blue' | None
        }
    """
    physics = get_physics_profile(profile)
    events = {
        'coin': False, 'brick_broken': False, 'fell_pit': False,
        'pipe_entry': None, 'bumped_block': None, 'landed': False,
        'hit_normal': None,
        'mushroom_block': None,
        'pre_move_bottom': mario.y + mario.h, 'pre_move_vy': mario.vy,
    }

    if mario.state == MarioState.DEAD:
        # dead Mario: just fall through the world
        mario.vy = min(mario.vy + physics.gravity, physics.max_fall_speed)
        mario.y += mario.vy
        return events

    if mario.pending_growth:
        try_grow_mario(mario, tilemap)

    pipe_actions = actions
    if mario.pipe_lock_frames > 0:
        mario.pipe_lock_frames -= 1
        actions = {}

    crouch_requested = (
        mario.state == MarioState.BIG
        and mario.on_ground
        and bool(actions.get('down'))
    )
    if mario.state != MarioState.BIG:
        mario.crouching = False
    elif crouch_requested and not mario.crouching:
        feet = mario.y + mario.h
        mario.crouching = True
        mario.y = feet - mario.h
    elif mario.crouching and not crouch_requested:
        feet = mario.y + mario.h
        standing_y = feet - MARIO_H_BIG
        can_stand = not any(
            tilemap.is_solid(col, row)
            for col, row in _tiles_for_rect(
                mario.x, standing_y, mario.w, MARIO_H_BIG
            )
        )
        if can_stand:
            mario.crouching = False
            mario.y = standing_y

    if mario.crouching:
        actions = {**actions, 'left': False, 'right': False, 'jump': False, 'run': False}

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

    if mario.crouching:
        jump_started = False
        mario.jump_buffer = 0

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

    mario.on_ground = False
    if abs(mario.vy) >= abs(mario.vx):
        coin, brick, bumped_block, y_normal, mushroom_block = _move_mario_y(mario, tilemap)
        x_normal = _move_mario_x(mario, tilemap, cam_x)
        hit_normal = y_normal or x_normal
    else:
        x_normal = _move_mario_x(mario, tilemap, cam_x)
        coin, brick, bumped_block, y_normal, mushroom_block = _move_mario_y(mario, tilemap)
        hit_normal = x_normal or y_normal

    events['coin'] = coin or _collect_overlapping_coins(mario, tilemap)
    events['brick_broken'] = brick
    events['bumped_block'] = bumped_block
    events['hit_normal'] = hit_normal
    events['mushroom_block'] = mushroom_block
    events['pre_move_bottom'] = pre_move_bottom
    events['pre_move_vy'] = pre_move_vy
    events['landed'] = not was_grounded and mario.on_ground
    events['pipe_entry'] = _detect_pipe_entry(mario, tilemap, pipe_actions)
    if events['pipe_entry']:
        mario.pipe_lock_frames = 18

    # ── pit detection ─────────────────────────────────────────────────────
    if mario.y + (mario.h / 2) > tilemap.pixel_height-TILE_SIZE:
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


def _move_mario_x(
    mario: Mario, tilemap: TileMap, cam_x: float
) -> Optional[Tuple[int, int]]:
    previous_x = mario.x
    mario.x += mario.vx
    if mario.x < cam_x:
        mario.x = float(cam_x)
        mario.vx = 0.0

    normal = _resolve_x(mario, tilemap, previous_x)
    if mario.x < cam_x:
        mario.x = float(cam_x)
        mario.vx = 0.0
    return normal


def _move_mario_y(
    mario: Mario, tilemap: TileMap
) -> Tuple[
    bool,
    bool,
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
]:
    previous_y = mario.y
    mario.y += mario.vy
    return _resolve_y(mario, tilemap, previous_y)


def _resolve_x(
    mario: Mario, tilemap: TileMap, previous_x: float
) -> Optional[Tuple[int, int]]:
    """Resolve horizontal overlap and return the outward collision normal."""
    if mario.vx == 0:
        return None

    candidates = _solid_tiles_for_rect(tilemap, mario.x, mario.y, mario.w, mario.h)
    if not candidates:
        return None
    candidates.sort(reverse=mario.vx < 0)
    for col, row in candidates:
        tile_x1 = col * TILE_SIZE
        tile_x2 = tile_x1 + TILE_SIZE
        tile_y1 = row * TILE_SIZE
        tile_y2 = tile_y1 + TILE_SIZE
        previous_overlap = max(
            0.0,
            min(previous_x + mario.w, tile_x2) - max(previous_x, tile_x1),
        )
        current_overlap = max(
            0.0,
            min(mario.x + mario.w, tile_x2) - max(mario.x, tile_x1),
        )
        if current_overlap <= previous_overlap:
            continue
        if not _overlaps(
            mario.x, mario.y, mario.x + mario.w, mario.y + mario.h,
            tile_x1, tile_y1, tile_x2, tile_y2,
        ):
            continue

        if mario.vx > 0:
            mario.x = tile_x1 - mario.w
            mario.vx = 0.0
            return (-1, 0)
        mario.x = tile_x2
        mario.vx = 0.0
        return (1, 0)
    return None


def _resolve_y(
    mario: Mario, tilemap: TileMap, previous_y: float
) -> Tuple[
    bool,
    bool,
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
]:
    """Resolve vertical collision and return tile interaction events."""
    coin = False
    brick = False
    bumped_block = None
    mushroom_block = None
    hit_normal = None
    if mario.vy == 0:
        return coin, brick, bumped_block, hit_normal, mushroom_block

    candidates = _solid_tiles_for_rect(tilemap, mario.x, mario.y, mario.w, mario.h)
    if not candidates:
        return coin, brick, bumped_block, hit_normal, mushroom_block
    center_x = mario.x + mario.w / 2
    center_col = int(center_x // TILE_SIZE)
    candidates.sort(
        key=lambda tile: (
            tile[1] if mario.vy > 0 else -tile[1],
            tile[0] != center_col,
            abs((tile[0] + 0.5) * TILE_SIZE - center_x),
        )
    )
    for col, row in candidates:
        tile_x1 = col * TILE_SIZE
        tile_y1 = row * TILE_SIZE
        tile_x2 = tile_x1 + TILE_SIZE
        tile_y2 = tile_y1 + TILE_SIZE
        previous_overlap = max(
            0.0,
            min(previous_y + mario.h, tile_y2) - max(previous_y, tile_y1),
        )
        current_overlap = max(
            0.0,
            min(mario.y + mario.h, tile_y2) - max(mario.y, tile_y1),
        )
        if current_overlap <= previous_overlap:
            continue
        if not _overlaps(
            mario.x, mario.y, mario.x + mario.w, mario.y + mario.h,
            tile_x1, tile_y1, tile_x2, tile_y2,
        ):
            continue

        if mario.vy > 0:
            mario.y = tile_y1 - mario.h
            mario.vy = 0.0
            mario.on_ground = True
            hit_normal = (0, -1)
        else:
            mario.y = tile_y2
            mario.vy = 0.0
            hit_normal = (0, 1)
            tile = tilemap.get(col, row)
            if tile == TileType.QUESTION:
                coin = tilemap.hit_block(col, row)
                if coin:
                    bumped_block = (col, row)
            elif tile == TileType.QUESTION_MUSHROOM:
                if tilemap.activate_mushroom_block(col, row):
                    bumped_block = (col, row)
                    mushroom_block = (col, row)
            elif tile == TileType.BRICK:
                bumped_block = (col, row)
                if mario.state == MarioState.BIG:
                    brick = tilemap.break_brick(col, row)
        break
    return coin, brick, bumped_block, hit_normal, mushroom_block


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


def move_mushroom(
    mushroom: Mushroom,
    tilemap: TileMap,
    profile: PhysicsProfile | str | None = None,
) -> None:
    """Move a Super Mushroom, turning at walls and falling into pits."""
    if not mushroom.active:
        return
    physics = get_physics_profile(profile)
    mushroom.vy = min(mushroom.vy + physics.gravity, physics.max_fall_speed)

    mushroom.x += mushroom.vx
    for col, row in _tiles_for_rect(
        mushroom.x, mushroom.y, mushroom.w, mushroom.h
    ):
        if row >= tilemap.height or not tilemap.is_solid(col, row):
            continue
        tile_left = col * TILE_SIZE
        tile_right = tile_left + TILE_SIZE
        if mushroom.vx > 0:
            mushroom.x = tile_left - mushroom.w
        elif mushroom.vx < 0:
            mushroom.x = tile_right
        mushroom.vx = -mushroom.vx
        break

    mushroom.y += mushroom.vy
    for col, row in _tiles_for_rect(
        mushroom.x, mushroom.y, mushroom.w, mushroom.h
    ):
        if row >= tilemap.height or not tilemap.is_solid(col, row):
            continue
        tile_top = row * TILE_SIZE
        tile_bottom = tile_top + TILE_SIZE
        if not _overlaps(
            mushroom.x, mushroom.y, mushroom.x + mushroom.w, mushroom.y + mushroom.h,
            col * TILE_SIZE, tile_top, (col + 1) * TILE_SIZE, tile_bottom,
        ):
            continue
        if mushroom.vy >= 0:
            mushroom.y = tile_top - mushroom.h
        else:
            mushroom.y = tile_bottom
        mushroom.vy = 0.0
        break

    if mushroom.y + mushroom.h > tilemap.pixel_height:
        mushroom.active = False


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


def move_koopa(
    koopa: Koopa,
    tilemap: TileMap,
    profile: PhysicsProfile | str | None = None,
) -> None:
    """Move a walking, shelled, or winged Koopa for one frame."""
    if koopa.state == KoopaState.DEAD:
        return

    physics = get_physics_profile(profile)
    if getattr(koopa, "wings", False):
        if koopa.origin_y is None:
            koopa.origin_y = koopa.y
        if koopa.vx:
            koopa.x += koopa.vx
            _resolve_koopa_x(koopa, tilemap, physics.goomba_speed)
        koopa.flight_phase += KOOPA_FLY_SPEED
        koopa.y = koopa.origin_y + math.sin(koopa.flight_phase) * KOOPA_FLY_AMPLITUDE
        return

    if koopa.shell_grace_frames > 0:
        koopa.shell_grace_frames -= 1
    if koopa.state == KoopaState.IN_SHELL:
        koopa.vx = 0.0
        koopa.shell_timer -= 1
        if koopa.shell_timer <= 0:
            koopa.state = KoopaState.WALKING
            koopa.vx = koopa.shell_direction * physics.goomba_speed

    if (
        koopa.state == KoopaState.WALKING
        and koopa.turns_at_edges
        and koopa.on_ground
        and koopa.vx
    ):
        direction = 1 if koopa.vx > 0 else -1
        ahead_col = int(
            (koopa.x + koopa.w / 2 + direction * TILE_SIZE) // TILE_SIZE
        )
        foot_row = int(koopa.y // TILE_SIZE) + 1
        if not tilemap.is_solid(ahead_col, foot_row):
            koopa.vx = -koopa.vx

    koopa.vy = min(koopa.vy + physics.gravity, physics.max_fall_speed)
    if koopa.vx:
        koopa.x += koopa.vx
        _resolve_koopa_x(koopa, tilemap, physics.goomba_speed)

    koopa.on_ground = False
    koopa.y += koopa.vy
    if koopa.y + koopa.h > tilemap.pixel_height:
        koopa.state = KoopaState.DEAD
        return
    _resolve_koopa_y(koopa, tilemap)


def _resolve_koopa_x(koopa: Koopa, tilemap: TileMap, walking_speed: float) -> None:
    for col, row in _tiles_for_rect(koopa.x, koopa.y, koopa.w, koopa.h):
        if not tilemap.is_solid(col, row):
            continue
        tile_left = col * TILE_SIZE
        tile_right = tile_left + TILE_SIZE
        if koopa.x + koopa.w <= tile_left or koopa.x >= tile_right:
            continue
        if koopa.vx > 0:
            koopa.x = tile_left - koopa.w
        elif koopa.vx < 0:
            koopa.x = tile_right
        if koopa.state == KoopaState.IN_SHELL:
            koopa.vx = 0.0
        elif koopa.state == KoopaState.SHELL_SLIDING:
            koopa.vx = -koopa.vx
        else:
            koopa.vx = -walking_speed if koopa.vx > 0 else walking_speed
        break


def _resolve_koopa_y(koopa: Koopa, tilemap: TileMap) -> None:
    for col, row in _tiles_for_rect(koopa.x, koopa.y, koopa.w, koopa.h):
        if not tilemap.is_solid(col, row):
            continue
        tile_top = row * TILE_SIZE
        tile_bottom = tile_top + TILE_SIZE
        if koopa.y + koopa.h <= tile_top or koopa.y >= tile_bottom:
            continue
        if koopa.vy >= 0:
            koopa.y = tile_top - koopa.h
            koopa.vy = 0.0
            koopa.on_ground = True
        else:
            koopa.y = tile_bottom
            koopa.vy = 0.0
        break


def move_piranha_plant(plant: PiranhaPlant, mario: Mario) -> None:
    """Cycle a pipe plant vertically, pausing while Mario is near its pipe."""
    if not plant.active:
        return
    pipe_centre = (plant.pipe_col-0.5) * TILE_SIZE 
    mario_near_pipe = (
        mario.x + mario.w * 2 > pipe_centre
        and mario.x - mario.w < pipe_centre + TILE_SIZE
        and abs(mario.y - plant.exposed_y) < TILE_SIZE
    )
    if mario_near_pipe and plant.y > plant.hidden_y-TILE_SIZE:
        return

    plant.y += plant.direction * PIRANHA_SPEED
    if plant.direction < 0 and plant.y <= plant.exposed_y:
        plant.y = plant.exposed_y
        plant.direction = 1
    elif plant.direction > 0 and plant.y >= plant.hidden_y:
        plant.y = plant.hidden_y
        plant.direction = -1


def move_bullet_bill(bullet: BulletBill, tilemap: TileMap) -> None:
    """Move a Bullet Bill horizontally without checking terrain collisions."""
    if not bullet.active:
        return
    bullet.x += bullet.vx
    if bullet.x + bullet.w < 0 or bullet.x > tilemap.pixel_width:
        bullet.active = False


# ── Collision helpers ─────────────────────────────────────────────────────────

def check_mario_goomba(
    mario: Mario,
    goomba: Goomba,
    pre_move_bottom: Optional[float] = None,
    pre_move_vy: Optional[float] = None,
) -> Optional[str]:
    return check_mario_enemy(mario, goomba, pre_move_bottom, pre_move_vy)


def check_mario_enemy(
    mario: Mario,
    enemy: Goomba | Koopa | PiranhaPlant | BulletBill,
    pre_move_bottom: Optional[float] = None,
    pre_move_vy: Optional[float] = None,
    can_stomp: bool = True,
) -> Optional[str]:
    """
    Returns:
        'stomp'  – Mario landed on a stompable enemy
        'hit'    – Side/bottom collision
        None     – No collision
    """
    # Most enemies are far away: reject on x before anything else.
    ml = mario.x
    mr = ml + mario.w
    gl = enemy.x
    gr = gl + enemy.w
    if ml >= gr or mr <= gl or not enemy.is_alive():
        return None

    mt = mario.y
    mb = mt + mario.h
    gt = enemy.y
    gb = gt + enemy.h

    if not _overlaps(ml, mt, mr, mb, gl, gt, gr, gb):
        return None

    if pre_move_bottom is None:
        pre_move_bottom = mb - mario.vy
    if pre_move_vy is None:
        pre_move_vy = mario.vy
    if can_stomp and pre_move_vy > 0 and pre_move_bottom <= gt + enemy.h * 0.4:
        return 'stomp'

    if mario.invincible_frames > 0 or mario.stomp_grace_frames > 0:
        return None

    return 'hit'
