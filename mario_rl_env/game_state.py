"""
game_state.py – Complete mutable world state for one episode.

GameState holds Mario, active enemies and power-ups, the TileMap copy,
step counter, etc.  The ``step()`` method advances the simulation
one frame given a dict of pressed actions.
"""

from __future__ import annotations
import copy
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

try:
    from .constants import (
        TILE_SIZE, SCREEN_W, MUSHROOM_W, MUSHROOM_H,
        BULLET_BILL_W, BULLET_BILL_H, BULLET_BILL_COOLDOWN,
        BULLET_BILL_SPEED, KOOPA_SHELL_SPEED, KOOPA_SHELL_REANIMATION_FRAMES,
        KOOPA_SHELL_GRACE_FRAMES,
        PhysicsProfile, get_physics_profile,
        REWARD_PER_TILE_RIGHT, REWARD_PER_TILE_LEFT,
        REWARD_KILL_ENEMY, REWARD_COIN, REWARD_MUSHROOM, REWARD_DEATH,
        REWARD_WIN, REWARD_TIME_STEP,
        MAX_STEPS_PER_EPISODE, HORIZONTAL_STUCK_STEPS,
    )
    from .tilemap import TileMap, TileType, parse_tilemap
    from .entities import (
        Mario, Goomba, Mushroom, Koopa, GreenKoopa, RedKoopa, FlyingKoopa,
        KoopaState, PiranhaPlant, CannonHead, BulletBill, MarioState,
        GoombaState,
    )
    from .physics import (
        move_mario, move_goomba, move_koopa, move_piranha_plant,
        move_bullet_bill, move_mushroom, check_mario_goomba,
        check_mario_enemy, try_grow_mario,
    )
except ImportError:
    from constants import (
        TILE_SIZE, SCREEN_W, MUSHROOM_W, MUSHROOM_H,
        BULLET_BILL_W, BULLET_BILL_H, BULLET_BILL_COOLDOWN,
        BULLET_BILL_SPEED, KOOPA_SHELL_SPEED, KOOPA_SHELL_REANIMATION_FRAMES,
        KOOPA_SHELL_GRACE_FRAMES,
        PhysicsProfile, get_physics_profile,
        REWARD_PER_TILE_RIGHT, REWARD_PER_TILE_LEFT,
        REWARD_KILL_ENEMY, REWARD_COIN, REWARD_MUSHROOM, REWARD_DEATH,
        REWARD_WIN, REWARD_TIME_STEP,
        MAX_STEPS_PER_EPISODE, HORIZONTAL_STUCK_STEPS,
    )
    from tilemap import TileMap, TileType, parse_tilemap
    from entities import (
        Mario, Goomba, Mushroom, Koopa, GreenKoopa, RedKoopa, FlyingKoopa,
        KoopaState, PiranhaPlant, CannonHead, BulletBill, MarioState,
        GoombaState,
    )
    from physics import (
        move_mario, move_goomba, move_koopa, move_piranha_plant,
        move_bullet_bill, move_mushroom, check_mario_goomba,
        check_mario_enemy, try_grow_mario,
    )


# Pixels per frame that a delayed camera moves on top of Mario's own speed.
CAMERA_CATCH_UP_SPEED = TILE_SIZE // 6


@dataclass
class StepResult:
    reward: float
    done: bool
    truncated: bool
    info: dict


@dataclass
class GameState:
    """
    All mutable state for a single episode.

    Parameters
    ----------
    tilemap_source : TileMap
        The *original* (unmodified) tilemap loaded from file.
        A fresh copy is cloned per episode so blocks can be consumed.
    """
    tilemap_source: TileMap        # immutable reference (never modified)
    physics_profile: PhysicsProfile | str = "nes"
    tilemap: TileMap = field(init=False)  # per-episode clone
    mario: Mario = field(init=False)
    goombas: List[Goomba] = field(init=False, default_factory=list)
    koopas: List[Koopa] = field(init=False, default_factory=list)
    piranha_plants: List[PiranhaPlant] = field(init=False, default_factory=list)
    cannons: List[CannonHead] = field(init=False, default_factory=list)
    bullet_bills: List[BulletBill] = field(init=False, default_factory=list)
    mushrooms: List[Mushroom] = field(init=False, default_factory=list)

    step_count: int = field(init=False, default=0)
    total_reward: float = field(init=False, default=0.0)
    done: bool = field(init=False, default=False)
    cam_x: int = field(init=False, default=0)
    # Catch up smoothly after a delay, for maps that grow while they are played.
    smooth_camera: bool = field(init=False, default=False)
    _cam_catch_up: float = field(init=False, default=0.0)

    # Track furthest x for progress reward
    _max_x: float = field(init=False, default=0.0)
    _prev_x: float = field(init=False, default=0.0)
    _horizontal_stuck_steps: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.physics_profile = get_physics_profile(self.physics_profile)
        self.reset()

    # ── Public API ───────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Initialise (or reinitialise) the episode."""
        self.tilemap = self.tilemap_source.clone()
        self.mario = self._spawn_mario()
        self.goombas = self._spawn_goombas()
        self.koopas = self._spawn_koopas()
        self.piranha_plants = self._spawn_piranha_plants()
        self.cannons = [
            CannonHead(col, row)
            for row, col in np.argwhere(
                self.tilemap.tiles == TileType.CANNON_HEAD
            ).tolist()
        ]
        self.bullet_bills = []
        self.mushrooms = []
        self.step_count = 0
        self.total_reward = 0.0
        self.done = False
        self.cam_x = 0
        self._cam_catch_up = 0.0
        self.mario.jump_buffer = 0
        self.mario.coyote_time = 0
        self._max_x = self.mario.x
        self._prev_x = self.mario.x
        self._horizontal_stuck_steps = 0

    def step(self, actions: dict) -> StepResult:
        """
        Advance simulation by one frame.

        Parameters
        ----------
        actions : dict
            Keys: 'left', 'right', 'jump', 'run', 'down'  (values: bool)

        Returns
        -------
        StepResult
        """
        if self.done:
            return StepResult(0.0, True, False,
                              {'step': self.step_count,
                               'message': 'episode already done'})

        reward = REWARD_TIME_STEP
        info: dict = {}

        # ── Physics ──────────────────────────────────────────────────────
        events = move_mario(
            self.mario, self.tilemap, actions, self.physics_profile, self.cam_x
        )
        if events.get('hit_normal') is not None:
            info['hit_normal'] = events['hit_normal']
        self._advance_camera()

        mushroom_block = events.get('mushroom_block')
        if mushroom_block is not None:
            col, row = mushroom_block
            self.mushrooms.append(Mushroom(
                x=col * TILE_SIZE + (TILE_SIZE - MUSHROOM_W) / 2,
                y=row * TILE_SIZE - MUSHROOM_H,
                vx=self.physics_profile.goomba_speed,
            ))
        for mushroom in self.mushrooms:
            move_mushroom(mushroom, self.tilemap, self.physics_profile)
            if (
                mushroom.active
                and self.mario.x < mushroom.x + mushroom.w
                and self.mario.x + self.mario.w > mushroom.x
                and self.mario.y < mushroom.y + mushroom.h
                and self.mario.y + self.mario.h > mushroom.y
            ):
                reward += REWARD_MUSHROOM * (
                    2 if self.mario.state == MarioState.BIG else 1
                )
                if self.mario.state == MarioState.SMALL:
                    try_grow_mario(self.mario, self.tilemap)
                mushroom.active = False
                info['mushroom_collected'] = True
        self.mushrooms = [mushroom for mushroom in self.mushrooms if mushroom.active]

        # Activate goombas when they enter the visible viewport so they
        # remain idle until the player can see them. This prevents enemies
        # from moving before the camera reaches them.
        for g in self.goombas:
            if (
                g.state == GoombaState.DEAD
                or g.x + g.w <= self.cam_x
                or g.y > self.tilemap.pixel_height
            ):
                g.state = GoombaState.DEAD
                continue
            # if goomba hasn't been activated yet, start moving when any
            # part of its bounding box becomes visible in the viewport
            if g.is_alive() and abs(g.vx) < 1e-6:
                if (g.x + g.w) >= self.cam_x and g.x <= self.cam_x + SCREEN_W:
                    # default direction: move left
                    g.vx = -self.physics_profile.goomba_speed

        for g in self.goombas:
            if g.state != GoombaState.DEAD:
                move_goomba(g, self.tilemap, self.physics_profile)

        for koopa in self.koopas:
            if (
                not koopa.is_alive()
                or koopa.x + koopa.w <= self.cam_x
                or koopa.y > self.tilemap.pixel_height
            ):
                koopa.state = KoopaState.DEAD
                continue
            if koopa.state == KoopaState.WALKING and koopa.vx == 0 and (
                koopa.x + koopa.w >= self.cam_x
                and koopa.x <= self.cam_x + SCREEN_W
            ):
                koopa.vx = -self.physics_profile.goomba_speed
            move_koopa(koopa, self.tilemap, self.physics_profile)

        for plant in self.piranha_plants:
            move_piranha_plant(plant, self.mario)

        for cannon in self.cannons:
            if cannon.cooldown > 0:
                cannon.cooldown -= 1
            if cannon.cooldown == 0:
                cannon_left = cannon.col * TILE_SIZE
                cannon_top = cannon.row * TILE_SIZE
                mario_near = (
                    self.mario.x < cannon_left + TILE_SIZE + 2
                    and self.mario.x + self.mario.w > cannon_left - 2
                    and self.mario.y < cannon_top + TILE_SIZE
                    and self.mario.y + self.mario.h > cannon_top
                )
                if mario_near:
                    cannon.cooldown = 1
                    continue
                self.bullet_bills.append(BulletBill(
                    x=float(cannon_left - BULLET_BILL_W),
                    y=float(cannon_top + (TILE_SIZE - BULLET_BILL_H) / 2),
                    vx=-BULLET_BILL_SPEED,
                ))
                cannon.cooldown = BULLET_BILL_COOLDOWN

        for bullet in self.bullet_bills:
            move_bullet_bill(bullet, self.tilemap)

        # ── Enemy interactions ────────────────────────────────────────────
        for shell in self.koopas:
            if shell.state != KoopaState.SHELL_SLIDING or shell.vx == 0:
                continue
            shell_left, shell_top = shell.x, shell.y
            shell_right, shell_bottom = shell_left + shell.w, shell_top + shell.h

            for goomba in self.goombas:
                if (
                    goomba.is_alive()
                    and shell_left < goomba.x + goomba.w
                    and shell_right > goomba.x
                    and shell_top < goomba.y + goomba.h
                    and shell_bottom > goomba.y
                ):
                    goomba.state = GoombaState.DEAD
                    reward += self._register_enemy_kill()
                    info['killed_goomba'] = True
                    info['shell_kills'] = info.get('shell_kills', 0) + 1

            for other in self.koopas:
                if (
                    other is not shell
                    and other.is_alive()
                    and shell_left < other.x + other.w
                    and shell_right > other.x
                    and shell_top < other.y + other.h
                    and shell_bottom > other.y
                ):
                    other.state = KoopaState.DEAD
                    reward += self._register_enemy_kill()
                    info['shell_kills'] = info.get('shell_kills', 0) + 1

            for plant in self.piranha_plants:
                if (
                    plant.active
                    and shell_left < plant.x + plant.w
                    and shell_right > plant.x
                    and shell_top < plant.y + plant.h
                    and shell_bottom > plant.y
                ):
                    plant.active = False
                    reward += self._register_enemy_kill()
                    info['shell_kills'] = info.get('shell_kills', 0) + 1

            for bullet in self.bullet_bills:
                if (
                    bullet.active
                    and shell_left < bullet.x + bullet.w
                    and shell_right > bullet.x
                    and shell_top < bullet.y + bullet.h
                    and shell_bottom > bullet.y
                ):
                    bullet.active = False
                    reward += self._register_enemy_kill()
                    info['shell_kills'] = info.get('shell_kills', 0) + 1

        if events['landed']:
            self.mario.stomp_chain = 0
        stomped_any = False
        hit_any = False
        for g in self.goombas:
            result = check_mario_goomba(
                self.mario, g, events['pre_move_bottom'], events['pre_move_vy']
            )
            if result == 'stomp':
                g.state = GoombaState.SQUISHED
                g.squish_timer = 15
                g.vx = 0.0
                reward += self._register_enemy_kill()
                info['killed_goomba'] = True
                stomped_any = True
            elif result == 'hit':
                hit_any = True

        for koopa in self.koopas:
            result = check_mario_enemy(
                self.mario, koopa, events['pre_move_bottom'], events['pre_move_vy']
            )
            if result == 'stomp':
                if koopa.state == KoopaState.SHELL_SLIDING:
                    if koopa.vx:
                        koopa.shell_direction = 1 if koopa.vx > 0 else -1
                    koopa.state = KoopaState.IN_SHELL
                    koopa.vx = 0.0
                    koopa.shell_timer = KOOPA_SHELL_REANIMATION_FRAMES
                    koopa.shell_grace_frames = 0
                elif koopa.state == KoopaState.IN_SHELL:
                    koopa.state = KoopaState.SHELL_SLIDING
                    koopa.shell_direction = (
                        1 if self.mario.cx < koopa.cx else -1
                    )
                    koopa.vx = koopa.shell_direction * KOOPA_SHELL_SPEED
                    koopa.shell_timer = 0
                    koopa.shell_grace_frames = KOOPA_SHELL_GRACE_FRAMES
                    info['kicked_shell'] = True
                elif isinstance(koopa, FlyingKoopa) and koopa.wings:
                    koopa.wings = False
                    koopa.vy = 0.0
                    koopa.on_ground = False
                    koopa.origin_y = None
                else:
                    if koopa.vx:
                        koopa.shell_direction = 1 if koopa.vx > 0 else -1
                    koopa.state = KoopaState.IN_SHELL
                    koopa.vx = 0.0
                    koopa.vy = 0.0
                    koopa.shell_timer = KOOPA_SHELL_REANIMATION_FRAMES
                info['stomped_koopa'] = True
                stomped_any = True
            elif result == 'hit':
                if koopa.state == KoopaState.IN_SHELL:
                    koopa.state = KoopaState.SHELL_SLIDING
                    koopa.shell_direction = (
                        1 if self.mario.cx < koopa.cx else -1
                    )
                    koopa.vx = koopa.shell_direction * KOOPA_SHELL_SPEED
                    koopa.shell_timer = 0
                    koopa.shell_grace_frames = KOOPA_SHELL_GRACE_FRAMES
                    info['kicked_shell'] = True
                elif (
                    koopa.state == KoopaState.SHELL_SLIDING
                    and koopa.shell_grace_frames > 0
                ):
                    continue
                else:
                    hit_any = True

        for plant in self.piranha_plants:
            if check_mario_enemy(
                self.mario, plant, events['pre_move_bottom'],
                events['pre_move_vy'], can_stomp=False,
            ) == 'hit':
                hit_any = True

        for bullet in self.bullet_bills:
            result = check_mario_enemy(
                self.mario, bullet, events['pre_move_bottom'], events['pre_move_vy']
            )
            if result == 'stomp':
                bullet.active = False
                reward += self._register_enemy_kill()
                info['stomped_bullet_bill'] = True
                stomped_any = True
            elif result == 'hit':
                hit_any = True

        if stomped_any:
            if self.mario.state != MarioState.DEAD:
                self.mario.vy = self.physics_profile.bounce_vy
            self.mario.stomp_grace_frames = max(
                self.mario.stomp_grace_frames,
                self.physics_profile.stomp_grace_frames,
            )
        if hit_any:
            died_from_damage = self._damage_mario()
            if died_from_damage:
                reward += REWARD_DEATH
            info['took_damage'] = True

        # ── Remove dead goombas ───────────────────────────────────────────
        self.goombas = [
            g for g in self.goombas
            if g.state != GoombaState.DEAD
            and g.x + g.w > self.cam_x
            and g.y <= self.tilemap.pixel_height
        ]
        self.koopas = [
            koopa for koopa in self.koopas
            if koopa.is_alive()
            and koopa.x + koopa.w > self.cam_x
            and koopa.y <= self.tilemap.pixel_height
        ]
        self.bullet_bills = [
            bullet for bullet in self.bullet_bills if bullet.active
        ]

        # ── Block events ─────────────────────────────────────────────────
        bumped_block = events.get('bumped_block')
        if bumped_block:
            col, row = bumped_block
            block_left = col * TILE_SIZE
            block_top = row * TILE_SIZE

            # Función auxiliar o condición directa para saber si el enemigo está justo encima
            def is_on_bumped_block(enemy) -> bool:
                return (
                    enemy.is_alive()
                    and enemy.x < block_left + TILE_SIZE
                    and enemy.x + enemy.w > block_left
                    and block_top - 4 <= enemy.y + enemy.h <= block_top + 2
                )

            # 1. Goombas
            for g in self.goombas:
                if is_on_bumped_block(g):
                    g.state = GoombaState.DEAD
                    reward += self._register_enemy_kill()
                    info['killed_goomba'] = True
            self.goombas = [g for g in self.goombas if g.state != GoombaState.DEAD]

            # 2. Koopas 
            for k in self.koopas:
                if is_on_bumped_block(k):
                    k.state = KoopaState.DEAD
                    reward += self._register_enemy_kill()
                    info['killed_koopa'] = True
            self.koopas = [k for k in self.koopas if k.state != KoopaState.DEAD]

            info['bumped_block'] = bumped_block

        if events.get('brick_broken'):
            info['brick_broken'] = True

        if events['coin']:
            self.mario.coins += 1
            self.mario.score += 200
            reward += REWARD_COIN
            info['coin'] = True

        if events.get('pipe_entry'):
            info['pipe_entry'] = events['pipe_entry']

        # ── Pit / death ───────────────────────────────────────────────────
        if events['fell_pit']:
            self.mario.state = MarioState.DEAD
            reward += REWARD_DEATH
            info['fell_pit'] = True

        # ── Progress reward ───────────────────────────────────────────────
        dx = self.mario.x - self._prev_x
        horizontal_progressed = False
        if dx > 0:
            progress = (self.mario.x - self._max_x)
            if progress > 0:
                reward += progress / TILE_SIZE * REWARD_PER_TILE_RIGHT
                self._max_x = self.mario.x
                horizontal_progressed = True
        elif dx < 0:
            reward += abs(dx) / TILE_SIZE * REWARD_PER_TILE_LEFT
        self._prev_x = self.mario.x

        # Stop episodes that stop making rightward progress.  Reset the
        # counter whenever Mario reaches a new furthest horizontal position.
        if horizontal_progressed:
            self._horizontal_stuck_steps = 0
            self._max_x = self.mario.x
        else:
            self._horizontal_stuck_steps += 1
        horizontal_stuck = (
            self._horizontal_stuck_steps >= HORIZONTAL_STUCK_STEPS
            and not self.done
        )
        if horizontal_stuck:
            info['stuck_horizontally'] = True

        # ── Win condition ─────────────────────────────────────────────────
        if self.mario.x >= (self.tilemap.width - 4) * TILE_SIZE:
            reward += REWARD_WIN
            info['won'] = True
            self.done = True

        # ── Death check ───────────────────────────────────────────────────
        if self.mario.state == MarioState.DEAD:
            self.done = True
            info['died'] = True

        # ── Truncation ────────────────────────────────────────────────────
        self.step_count += 1
        truncated = (
            horizontal_stuck
            or (self.step_count >= MAX_STEPS_PER_EPISODE and not self.done)
        )

        self.total_reward += reward

        info.update({
            'step':         self.step_count,
            'mario_x':      self.mario.x,
            'mario_y':      self.mario.y,
            'mario_vx':     self.mario.vx,
            'mario_vy':     self.mario.vy,
            'on_ground':    self.mario.on_ground,
            'coins':        self.mario.coins,
            'score':        self.mario.score,
            'kills':        self.mario.kills,
            'mario_state':  self.mario.state.name,
            'total_reward': self.total_reward,
            'n_goombas':    len(self.goombas),
            'cam_x':        self.cam_x,
            'stomp_chain':  self.mario.stomp_chain,
            'lives':        self.mario.lives,
        })

        if self.done or truncated:
            info['episode'] = {
                'total_reward': self.total_reward,
                'steps':        self.step_count,
                'coins':        self.mario.coins,
                'score':        self.mario.score,
                'kills':        self.mario.kills,
                'max_x':        self._max_x,
                'won':          info.get('won', False),
                'stuck_horizontally': info.get('stuck_horizontally', False),
                'termination_reason': (
                    'win' if info.get('won')
                    else 'death' if info.get('died')
                    else 'horizontal_stuck' if info.get('stuck_horizontally')
                    else 'truncated'
                ),
            }

        return StepResult(
            reward=reward,
            done=self.done,
            truncated=truncated,
            info=info,
        )

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _advance_camera(self) -> None:
        """Advance the one-way camera once Mario passes its seven-tile anchor."""
        max_cam = max(0, self.tilemap.pixel_width - SCREEN_W)
        previous = self.cam_x
        if self.mario.x > self.cam_x + 7 * TILE_SIZE:
            target = int(self.mario.x - 7 * TILE_SIZE)
            self.cam_x = max(self.cam_x, min(target, max_cam))
        if self.smooth_camera:
            # Mario's own movement is always followed; only the rest is limited.
            followed = max(0.0, self.mario.x - self._prev_x)
            self._cam_catch_up = max(0.0, min(
                self.cam_x - previous - followed, self._cam_catch_up + 1, CAMERA_CATCH_UP_SPEED
            ))
            self.cam_x = min(self.cam_x, previous + math.ceil(followed + self._cam_catch_up))

    def _register_enemy_kill(self) -> float:
        chain_scores = (100, 200, 400, 500, 800, 1000, 2000, 4000, 5000, 8000)
        chain_index = self.mario.stomp_chain
        self.mario.stomp_chain += 1
        self.mario.kills += 1
        if chain_index < len(chain_scores):
            self.mario.score += chain_scores[chain_index]
        else:
            self.mario.lives += 1
        return REWARD_KILL_ENEMY

    def _spawn_mario(self) -> Mario:
        """
        Place Mario just above ground at the first column that is both
        open (air above ground) and clear of enemy spawns by ≥3 tiles.
        """
        tm = self.tilemap_source
        try:
            from .constants import MARIO_W, MARIO_H
        except ImportError:
            from constants import MARIO_W, MARIO_H

        enemy_cols = {c for c, r in tm.enemy_spawns}
        clearance = 3

        start_col = 1
        start_row = 1
        for col in range(1, min(8, tm.width)):

            solid_rows = [r for r in range(tm.height) if tm.is_solid(col, r)]
            landings = [x for x in solid_rows if not x-1 in solid_rows]
            if not landings:
                start_col = 1
                start_row = 1
                break

            lowest_land = max(landings)
            if lowest_land >= 2:
                start_col = col
                start_row = lowest_land - 1
                break

        x = start_col * TILE_SIZE + (TILE_SIZE - MARIO_W) // 2
        y = start_row * TILE_SIZE
        return Mario(x=float(x), y=float(y))

    def _spawn_goombas(self) -> List[Goomba]:
        """Instantiate one Goomba per enemy spawn in the tilemap."""
        goombas: List[Goomba] = []
        try:
            from .constants import GOOMBA_W, GOOMBA_H
        except ImportError:
            from constants import GOOMBA_W, GOOMBA_H
        # avoid spawning enemies right next to Mario's spawn column
        clearance_cols = 3
        try:
            mario_col = int(self.mario.cx // TILE_SIZE)
        except Exception:
            mario_col = None

        enemy_entities = self.tilemap_source.enemy_entities
        spawns = (
            [(col, row) for col, row in self.tilemap_source.enemy_spawns]
            if enemy_entities is None
            else [
                (spawn.col, spawn.row)
                for spawn in enemy_entities
                if spawn.kind == 'goomba'
            ]
        )
        for col, row in spawns:
            if mario_col is not None and abs(col - mario_col) <= clearance_cols:
                # skip enemy spawn near mario start
                continue
            x = col * TILE_SIZE + (TILE_SIZE - GOOMBA_W) // 2
            y = row * TILE_SIZE
            # spawn idle; activate when entering the viewport
            g = Goomba(x=float(x), y=float(y), vx=0.0)
            goombas.append(g)
        return goombas

    def _spawn_koopas(self) -> List[Koopa]:
        koopas: List[Koopa] = []
        try:
            from .constants import KOOPA_W
        except ImportError:
            from constants import KOOPA_W
        mario_col = int(self.mario.cx // TILE_SIZE)
        for spawn in self.tilemap_source.enemy_entities or ():
            if spawn.kind not in ('green_koopa', 'red_koopa', 'flying_koopa'):
                continue
            if abs(spawn.col - mario_col) <= 3:
                continue
            x = spawn.col * TILE_SIZE + (TILE_SIZE - KOOPA_W) / 2
            y = spawn.row * TILE_SIZE
            if spawn.kind == 'green_koopa':
                koopa = GreenKoopa(x=float(x), y=float(y))
            elif spawn.kind == 'red_koopa':
                koopa = RedKoopa(x=float(x), y=float(y))
            else:
                koopa = FlyingKoopa(
                    x=float(x), y=float(y), origin_y=float(y)
                )
            koopas.append(koopa)
        return koopas

    def _spawn_piranha_plants(self) -> List[PiranhaPlant]:
        plants: List[PiranhaPlant] = []
        mario_col = int(self.mario.cx // TILE_SIZE)
        for spawn in self.tilemap_source.enemy_entities or ():
            if spawn.kind != 'piranha' or abs(spawn.col - mario_col) <= 3:
                continue
            plants.append(PiranhaPlant.from_spawn(spawn.col, spawn.row))
        return plants

    def _damage_mario(self) -> bool:
        """Apply one hit to Mario, returning whether it caused a death."""
        if self.mario.state == MarioState.BIG:
            feet = self.mario.y + self.mario.h
            self.mario.state = MarioState.SMALL
            self.mario.crouching = False
            self.mario.y = feet - self.mario.h
            self.mario.invincible_frames = self.physics_profile.invincibility_frames
            self.mario.pending_growth = False
            return False
        else:
            self.mario.state = MarioState.DEAD
            self.mario.vy = -8.0   # death bounce
            return True
