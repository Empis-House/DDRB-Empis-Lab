"""
pipe_transition.py – Travel between difficulty worlds through a red/blue pipe.

Mario sinks into the pipe, the view closes on him, the next world is announced
and the view opens there. The game is frozen meanwhile, but the window keeps
responding, also when the next world is still being generated.
"""

from __future__ import annotations

from typing import Any, Callable, List

SINK_SECONDS = 0.30
CLOSE_SECONDS = 0.20
MESSAGE_SECONDS = 0.35
OPEN_SECONDS = 0.25


class PipeTransition:
    """Animation steps, in the order enter → wait → leave."""

    def __init__(self, env: Any, fps: int):
        self.env = env
        self.fps = max(1, int(fps))
        self.interrupted = False  # the player asked to quit
        self._go_back = False

    def __enter__(self) -> "PipeTransition":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.env.set_pipe_effect(None)

    def enter(self) -> None:
        self._animate(SINK_SECONDS, lambda t: (t, 1.0))
        self._animate(CLOSE_SECONDS, lambda t: (1.0, 1.0 - t))

    def wait(self, ready: Callable[[], bool], lines: List[str]) -> bool:
        """Announce the next world until it is ready. False if the player gave up."""
        self._go_back = False
        shown = 0
        while not self.interrupted:
            is_ready = ready()
            if is_ready and shown >= MESSAGE_SECONDS * self.fps:
                return True
            if not is_ready and self._go_back:
                return False
            extra = [] if is_ready else ["BUILDING THE WORLD...", "JUMP: go back"]
            self._frame(1.0, 0.0, lines + extra)
            shown += 1
        return False

    def leave(self, from_pipe: bool) -> None:
        sink = 1.0 if from_pipe else 0.0
        self._animate(OPEN_SECONDS, lambda t: (sink, t))
        if from_pipe:
            self._animate(SINK_SECONDS, lambda t: (1.0 - t, 1.0))

    def _animate(self, seconds: float, effect: Callable[[float], tuple]) -> None:
        frames = max(1, round(seconds * self.fps))
        for frame in range(1, frames + 1):
            if self.interrupted:
                return
            sink, view = effect(frame / frames)
            self._frame(sink, view, [])

    def _frame(self, sink: float, view: float, lines: List[str]) -> None:
        import pygame

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)
            ):
                # The main loop owns quitting: hand the event back to it.
                pygame.event.post(event)
                self.interrupted = True
                return
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_z, pygame.K_SPACE):
                self._go_back = True
        self.env.set_pipe_effect((sink, view, lines))
        self.env.render()


def stand_on_floor(mario: Any) -> None:
    """New worlds spawn Mario inside the tile above the floor: put him down on it."""
    from constants import TILE_SIZE

    mario.y = float(-(-(mario.y + mario.h) // TILE_SIZE) * TILE_SIZE - mario.h)


def carry_mario(source: Any, env: Any) -> None:
    """Give the Mario of the world just loaded the counters and power of ``source``."""
    mario, tilemap = env._gs.mario, env._gs.tilemap
    for name in ("coins", "score", "kills", "lives", "invincible_frames"):
        setattr(mario, name, getattr(source, name))
    mario.vx = mario.vy = 0.0

    # By name: a saved world keeps its own state, only size and feet matter here.
    states = type(mario.state)
    feet = mario.y + mario.h
    mario.crouching = False
    mario.pending_growth = False
    mario.state = states.SMALL
    small_y = feet - mario.h
    mario.y = small_y
    if source.state.name == "BIG" or source.pending_growth:
        mario.state = states.BIG
        mario.y = feet - mario.h
        if _hits_ceiling(mario, tilemap, small_y):
            mario.state = states.SMALL
            mario.y = small_y
            mario.pending_growth = True  # grows as soon as there is room


def _hits_ceiling(mario: Any, tilemap: Any, below: float) -> bool:
    """Is there anything solid in the part of ``mario`` above ``below``?"""
    from constants import TILE_SIZE

    cols = range(int(mario.x // TILE_SIZE), int((mario.x + mario.w - 1) // TILE_SIZE) + 1)
    rows = range(int(mario.y // TILE_SIZE), int((below - 1) // TILE_SIZE) + 1)
    return any(tilemap.is_solid(col, row) for col in cols for row in rows)
