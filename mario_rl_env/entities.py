"""
entities.py – Dataclass definitions for Mario and game entities.

All positions are in pixel-space (float).
(x, y) is the TOP-LEFT corner of the entity's AABB bounding box.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Tuple

try:
    from .constants import (
        MARIO_W, MARIO_H, MARIO_H_BIG, GOOMBA_W, GOOMBA_H, KOOPA_W, KOOPA_H,
        PIRANHA_W, PIRANHA_H, BULLET_BILL_W, BULLET_BILL_H,
        MUSHROOM_W, MUSHROOM_H, TILE_SIZE,
    )
except ImportError:
    from constants import (
        MARIO_W, MARIO_H, MARIO_H_BIG, GOOMBA_W, GOOMBA_H, KOOPA_W, KOOPA_H,
        PIRANHA_W, PIRANHA_H, BULLET_BILL_W, BULLET_BILL_H,
        MUSHROOM_W, MUSHROOM_H, TILE_SIZE,
    )

# Hitbox sizes (w, h) are read many times per frame.  They are plain,
# unannotated class attributes, so they are not dataclass fields.


class MarioState(Enum):
    SMALL      = auto()   # one tile tall
    BIG        = auto()   # two tiles tall
    DEAD       = auto()   # death animation, then episode ends


class GoombaState(Enum):
    ALIVE  = auto()
    SQUISHED = auto()   # stomped; plays squish for N frames then removed
    DEAD   = auto()


class KoopaState(Enum):
    WALKING = auto()
    IN_SHELL = auto()
    SHELL = IN_SHELL
    SHELL_SLIDING = auto()
    DEAD = auto()


@dataclass
class Mario:
    x: float           # left edge (px)
    y: float           # top  edge (px)
    vx: float = 0.0    # velocity x  (px/frame)
    vy: float = 0.0    # velocity y  (px/frame)

    on_ground: bool = False
    facing_right: bool = True
    running: bool = False
    crouching: bool = False
    jump_buffer: int = 0         # frames of buffered jump input
    coyote_time: int = 0         # frames of coyote time for jumps
    previous_jump: bool = False
    jump_speed_cap: float = 0.0
    jump_gravity: float = 0.0
    fall_gravity: float = 0.0
    previous_down: bool = False
    pipe_entry_latched: bool = False
    pipe_lock_frames: int = 0
    stomp_chain: int = 0

    state: MarioState = MarioState.SMALL
    invincible_frames: int = 0   # brief invincibility after taking damage
    stomp_grace_frames: int = 0
    pending_growth: bool = False

    # statistics this episode
    coins: int = 0
    score: int = 0
    kills: int = 0
    lives: int = 3

    w = MARIO_W

    @property
    def h(self) -> int:
        if self.state == MarioState.BIG:
            return MARIO_H if self.crouching else MARIO_H_BIG
        return MARIO_H

    @property
    def cx(self) -> float:
        """Centre x."""
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        """Centre y."""
        return self.y + self.h / 2

    def rect(self) -> Tuple[float, float, float, float]:
        """(left, top, right, bottom) in pixel-space."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def is_alive(self) -> bool:
        return self.state != MarioState.DEAD


@dataclass
class Goomba:
    x: float
    y: float
    vx: float = 0.0     # set to -GOOMBA_SPEED on creation
    vy: float = 0.0

    state: GoombaState = GoombaState.ALIVE
    squish_timer: int = 0    # frames remaining in squish animation
    on_ground: bool = False

    w = GOOMBA_W
    h = GOOMBA_H

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def rect(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def is_alive(self) -> bool:
        return self.state == GoombaState.ALIVE


@dataclass
class Koopa:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    state: KoopaState = KoopaState.WALKING
    on_ground: bool = False
    turns_at_edges: bool = False
    shell_timer: int = 0
    shell_grace_frames: int = 0
    shell_direction: int = -1

    w = KOOPA_W
    h = KOOPA_H

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def is_alive(self) -> bool:
        return self.state != KoopaState.DEAD


@dataclass
class GreenKoopa(Koopa):
    pass


@dataclass
class RedKoopa(Koopa):
    turns_at_edges: bool = True


@dataclass
class FlyingKoopa(Koopa):
    wings: bool = True
    origin_y: float | None = None
    flight_phase: float = 0.0


@dataclass
class PiranhaPlant:
    x: float
    y: float
    pipe_col: int
    exposed_y: float
    hidden_y: float
    direction: int = -1
    active: bool = True

    w = PIRANHA_W
    h = PIRANHA_H

    @classmethod
    def from_spawn(cls, col: int, row: int) -> PiranhaPlant:
        """Build a hidden plant centred on the pipe whose right column is ``col``."""
        hidden_y = float((row + 2) * TILE_SIZE)
        return cls(
            x=float(col * TILE_SIZE - PIRANHA_W / 2),
            y=hidden_y,
            pipe_col=col,
            exposed_y=float(row * TILE_SIZE),
            hidden_y=hidden_y,
        )

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def is_alive(self) -> bool:
        return self.active


@dataclass
class CannonHead:
    col: int
    row: int
    cooldown: int = 0


@dataclass
class BulletBill:
    x: float
    y: float
    vx: float
    active: bool = True

    w = BULLET_BILL_W
    h = BULLET_BILL_H

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def is_alive(self) -> bool:
        return self.active


@dataclass
class Mushroom:
    x: float
    y: float
    vx: float = 1.0
    vy: float = 0.0
    active: bool = True

    w = MUSHROOM_W
    h = MUSHROOM_H

    def rect(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)
