"""
warmup.py – Playable waiting room of the infinite mode.

While the first worlds are generated the player fights in a small fixed arena:

  * Kills raise the combo; a higher combo brings more enemies and more rewards.
  * What would normally kill Mario resets the combo and takes time off the counter.
  * Collected rewards become extra time for the match that follows.
  * Mario starts the match big if he ends the warm-up big.

If the counter runs out before the worlds are ready, Big Mario waits in a joke
map: a 3x3 box he does not fit out of, at the end of a serpentine maze that very
slowly brings random enemies to him.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, replace
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .constants import KOOPA_W, GOOMBA_W, MARIO_H_BIG, MARIO_W, MUSHROOM_H, MUSHROOM_W, TILE_SIZE
    from .entities import FlyingKoopa, Goomba, GreenKoopa, MarioState, Mushroom
    from .game_state import GameState, StepResult
    from .tilemap import TileType, parse_tilemap
except ImportError:
    from constants import KOOPA_W, GOOMBA_W, MARIO_H_BIG, MARIO_W, MUSHROOM_H, MUSHROOM_W, TILE_SIZE
    from entities import FlyingKoopa, Goomba, GreenKoopa, MarioState, Mushroom
    from game_state import GameState, StepResult
    from tilemap import TileType, parse_tilemap

_MAPS_DIR = Path(__file__).resolve().parent.parent / "Super_Mario_Brothers_Maps" / "Warmup"
CHALLENGE_MAP = _MAPS_DIR / "challenge.txt"
TRAP_MAP = _MAPS_DIR / "trap.txt"

COUNTER_SECONDS = 60.0
HIT_PENALTY_SECONDS = 10.0
COIN_BONUS_SECONDS = 0.5
MUSHROOM_BONUS_SECONDS = 5.0
MUSHROOM_EVERY_COMBO = 5

# Challenge arena: enemies drop out of these hanging pipes (left column, row below).
_PIPE_COLS = (3, 12, 20)
_PIPE_EXIT_ROW = 3
_FLIGHT_ROW = 4
_PIT_ROW = 12
_SAFE_COLS = 4          # nothing dangerous appears closer to Mario than this

# Trap: enemies enter at the start of the maze; a few are already on their way.
_TRAP_MARIO = (2, 12)   # column, floor row
_TRAP_START = (1, 1)
_TRAP_SEEDS = ((16, 11, -1), (10, 9, 1), (18, 7, -1), (8, 5, 1), (14, 3, -1))
_TRAP_ENEMY_SPEED = 0.75
_TRAP_SPAWN_SECONDS = 6.0
_TRAP_MAX_ENEMIES = 10
_TRAP_RELEASE_SECONDS = 2.0


class ArenaState(GameState):
    """A closed room: no death, goal, scrolling or time limit for standing still."""

    lost_life = False  # this step held something that would have killed Mario

    def step(self, actions: Dict[str, bool]) -> StepResult:
        self.lost_life = False
        self._horizontal_stuck_steps = 0
        result = super().step(actions)
        if result.info.get("fell_pit"):
            self._respawn_mario()
        self.done = False
        result.info.pop("died", None)
        result.info.pop("episode", None)
        return replace(result, done=False, truncated=False)

    def _advance_camera(self) -> None:
        pass

    def _damage_mario(self) -> bool:
        if self.mario.state == MarioState.BIG:
            return super()._damage_mario()
        self.lost_life = True
        self.mario.invincible_frames = self.physics_profile.invincibility_frames
        return False

    def _respawn_mario(self) -> None:
        start = self._spawn_mario()
        mario = self.mario
        mario.x, mario.y, mario.vx, mario.vy = start.x, start.y, 0.0, 0.0
        mario.state = MarioState.SMALL
        mario.crouching = mario.pending_growth = False
        mario.invincible_frames = self.physics_profile.invincibility_frames
        self.lost_life = True


class TrapState(ArenaState):
    """Mario stays big, so he can never leave the box."""

    def step(self, actions: Dict[str, bool]) -> StepResult:
        # A running slide while crouched would fit through the exit.
        return super().step({**actions, "down": False})

    def _damage_mario(self) -> bool:
        self.mario.invincible_frames = self.physics_profile.invincibility_frames
        return False


@dataclass
class WarmupResult:
    outcome: str  # "ready" | "failed" | "quit"
    bonus_seconds: float = 0.0
    best_combo: int = 0
    big: bool = False  # Mario ended the warm-up big


class Warmup:
    """Rules of the waiting room, advanced by ``tick`` with the elapsed seconds."""

    def __init__(self, env: Any, rng: Optional[random.Random] = None,
                 counter_seconds: float = COUNTER_SECONDS):
        self.env = env
        self.rng = rng or random.Random()
        self.counter = float(counter_seconds)
        self.combo = 0
        self.best_combo = 0
        self.bonus_seconds = 0.0
        self.trapped = False
        self.finished = False
        self._enemy_wait = 1.5
        self._reward_wait = 0.0
        self._release_wait = _TRAP_RELEASE_SECONDS
        self._install(ArenaState(
            tilemap_source=parse_tilemap(str(CHALLENGE_MAP)), physics_profile=env.physics_profile))

    # ── Difficulty curve ──────────────────────────────────────────────────────

    @property
    def max_enemies(self) -> int:
        return min(10, 2 + self.combo // 2)

    @property
    def max_coins(self) -> int:
        return min(12, 3 + self.combo // 2)

    @property
    def spawn_seconds(self) -> float:
        return max(0.6, 2.5 - 0.15 * self.combo)

    # ── Main update ───────────────────────────────────────────────────────────

    def tick(self, actions: Dict[str, bool], dt: float, ready: bool = False) -> None:
        kills, coins = self.state.mario.kills, self.state.mario.coins
        _, _, _, _, info = self.env.step_with_actions(actions)
        if self.trapped:
            self._tick_trap(dt, ready)
            return

        if self.state.lost_life:
            self.combo = 0
            self.counter -= HIT_PENALTY_SECONDS
        else:
            for _ in range(self.state.mario.kills - kills):
                self.combo += 1
                if self.combo % MUSHROOM_EVERY_COMBO == 0:
                    self._drop_mushroom()
        self.best_combo = max(self.best_combo, self.combo)
        self.bonus_seconds += (self.state.mario.coins - coins) * COIN_BONUS_SECONDS
        if info.get("mushroom_collected"):
            self.bonus_seconds += MUSHROOM_BONUS_SECONDS

        self.counter = max(0.0, self.counter - dt)
        if self.counter == 0.0:
            if ready:
                self.finished = True
            else:
                self._enter_trap()
            return

        self._enemy_wait -= dt
        if self._enemy_wait <= 0.0 and self._enemy_count() < self.max_enemies:
            self._spawn_challenge_enemy()
            self._enemy_wait = self.spawn_seconds
        self._reward_wait -= dt
        if self._reward_wait <= 0.0 and self._coin_count() < self.max_coins:
            self._spawn_coin()
            self._reward_wait = self.spawn_seconds / 2

    def overlay_lines(self, ready: bool) -> List[str]:
        bonus = f"MATCH TIME  +{self.bonus_seconds:.0f}s"
        if self.trapped:
            return ["WORLD READY!" if ready else "STILL BUILDING THE WORLD...",
                    "MAKE YOURSELF COMFORTABLE", bonus]
        return [
            "WORLD READY - ENTER: play" if ready else "BUILDING THE WORLD...",
            f"COUNTER  {self.counter:0.1f}s",
            f"COMBO  x{self.combo}  (best x{self.best_combo})",
            bonus,
            "KILL: combo  ITEMS: match time",
            f"GET HIT: combo lost, -{HIT_PENALTY_SECONDS:.0f}s",
        ]

    # ── Challenge ─────────────────────────────────────────────────────────────

    def _enemy_count(self) -> int:
        return len(self.state.goombas) + len(self.state.koopas)

    def _coin_count(self) -> int:
        return int((self.state.tilemap.tiles == TileType.COIN).sum())

    def _mario_col(self) -> int:
        return int(self.state.mario.cx // TILE_SIZE)

    def _spawn_challenge_enemy(self) -> None:
        kinds = [Goomba] * 3
        if self.combo >= 3:
            kinds.append(GreenKoopa)
        if self.combo >= 6 and not any(getattr(k, "wings", False) for k in self.state.koopas):
            kinds.append(FlyingKoopa)
        kind = self.rng.choice(kinds)
        cols = [col for col in _PIPE_COLS if abs(col - self._mario_col()) > _SAFE_COLS]
        row = _FLIGHT_ROW if kind is FlyingKoopa else _PIPE_EXIT_ROW
        # The pipes are far enough apart for one of them to be clear at any time.
        self._add_enemy(kind, self.rng.choice(cols), row, self.rng.choice((-1, 1)))

    def _reward_cells(self) -> List[Tuple[int, int]]:
        """Free cells standing on a platform, away from Mario and from the pit."""
        tilemap = self.state.tilemap
        return [
            (col, row)
            for row in range(_PIPE_EXIT_ROW, _PIT_ROW)
            for col in range(1, tilemap.width - 5)
            if tilemap.get(col, row) == TileType.AIR
            and tilemap.is_solid(col, row + 1)
            and abs(col - self._mario_col()) > 2
        ]

    def _spawn_coin(self) -> None:
        col, row = self.rng.choice(self._reward_cells())
        self.state.tilemap.tiles[row, col] = TileType.COIN

    def _drop_mushroom(self) -> None:
        col, row = self.rng.choice(self._reward_cells())
        self.state.mushrooms.append(Mushroom(
            x=col * TILE_SIZE + (TILE_SIZE - MUSHROOM_W) / 2,
            y=float((row + 1) * TILE_SIZE - MUSHROOM_H),
            vx=self.state.physics_profile.goomba_speed,
        ))

    # ── Trap ──────────────────────────────────────────────────────────────────

    def _enter_trap(self) -> None:
        self.trapped = True
        self.combo = 0
        profile = replace(self.env.physics_profile, goomba_speed=_TRAP_ENEMY_SPEED)
        state = TrapState(tilemap_source=parse_tilemap(str(TRAP_MAP)), physics_profile=profile)
        col, floor_row = _TRAP_MARIO
        state.mario.state = MarioState.BIG
        state.mario.x = col * TILE_SIZE + (TILE_SIZE - MARIO_W) / 2
        state.mario.y = float(floor_row * TILE_SIZE - MARIO_H_BIG)
        self._install(state)
        for seed_col, row, direction in _TRAP_SEEDS:
            self._add_enemy(self.rng.choice((Goomba, GreenKoopa)), seed_col, row, direction)
        self._enemy_wait = _TRAP_SPAWN_SECONDS

    def _tick_trap(self, dt: float, ready: bool) -> None:
        if ready:
            # A short notice, so keys still held do not leak into the next screen.
            self._release_wait -= dt
            self.finished = self._release_wait <= 0.0
        self._enemy_wait -= dt
        if self._enemy_wait <= 0.0 and self._enemy_count() < _TRAP_MAX_ENEMIES:
            self._add_enemy(self.rng.choice((Goomba, GreenKoopa)), *_TRAP_START, 1)
            self._enemy_wait = _TRAP_SPAWN_SECONDS

    # ── Shared ────────────────────────────────────────────────────────────────

    def _install(self, state: ArenaState) -> None:
        self.state = state
        self.env._gs = state
        self.env._tilemap_source = state.tilemap_source

    def _add_enemy(self, kind: type, col: int, row: int, direction: int) -> None:
        width = GOOMBA_W if kind is Goomba else KOOPA_W
        enemy = kind(
            x=col * TILE_SIZE + (TILE_SIZE - width) / 2,
            y=float(row * TILE_SIZE),
            vx=direction * self.state.physics_profile.goomba_speed,
        )
        (self.state.goombas if kind is Goomba else self.state.koopas).append(enemy)


def play_warmup(
    env: Any,
    bootstrap: Future,
    read_actions: Callable[[], Dict[str, bool]],
    rng: Optional[random.Random] = None,
) -> WarmupResult:
    """Run the waiting room until ``bootstrap`` is done and the player moves on."""
    import pygame

    warmup = Warmup(env, rng)
    outcome = ""
    last = time.monotonic()
    while not outcome:
        ready = bootstrap.done()
        if ready and bootstrap.exception() is not None:
            outcome = "failed"
            break
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                outcome = "quit"
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    outcome = "quit"
                elif event.key == pygame.K_RETURN and ready and not outcome:
                    outcome = "ready"
        if outcome:
            break

        now = time.monotonic()
        # Capped, so dragging the window does not eat the counter.
        dt, last = min(0.1, now - last), now
        env.set_overlay_box_lines(warmup.overlay_lines(ready))
        warmup.tick(read_actions(), dt, ready)
        if warmup.finished:
            outcome = "ready"
    env.set_overlay_box_lines([])
    mario = warmup.state.mario
    big = mario.state == MarioState.BIG or mario.pending_growth
    return WarmupResult(outcome, warmup.bonus_seconds, warmup.best_combo, big)
