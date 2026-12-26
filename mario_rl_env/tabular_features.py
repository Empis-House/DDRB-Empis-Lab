"""Compact discrete state for ``tabular_q``, computed from ``features_layers``.

A Q-table only learns if states repeat. Using the whole observation as the key makes nearly
every state unique, so this module summarises it into five small numbers relative to Mario:

* ``context``: the jump context of ``linear_features`` (can jump, jump held, rising, falling)
* ``speed``: still or moving left, slow or walking, running
* ``wall``: distance and height of the first wall ahead at Mario's feet
* ``pit``: distance and width of the first pit ahead
* ``enemy``: distance and relative height of the nearest enemy ahead

It aggregates the binary features of ``linear_sarsa_fa`` and reads nothing else, so both agents
start from the same information and only the tabular one loses detail (several situations share
a state). That aliasing is the limit this baseline is meant to show.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Tuple

import numpy as np

from . import linear_features as lf

# Change this name whenever the encoding changes: checkpoints store it and refuse to load otherwise.
STATE_SET = f"ego_compact_v1<{lf.FEATURE_SET}>"

STATE_COMPONENTS = ("context", "speed", "wall", "pit", "enemy")

# Column offset -> distance bin (0 = nothing close enough to matter).
_WALL_BIN = {1: 1, 2: 2, 3: 3, 4: 3}
_PIT_BIN = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4}
_ENEMY_BIN = {0: 1, 1: 1, 2: 2, 3: 3, 4: 3}
_MAX_WALL_HEIGHT = 4     # 4 means "four tiles or more"
_WIDE_PIT = 3            # pits of this many columns or more are "wide"
_SPEED_BIN = (0, 0, 1, 1, 2)  # linear_features: left, still, slow, walk, run

COMPONENT_SIZES = (
    len(lf.CONTEXTS),
    3,
    1 + 3 * _MAX_WALL_HEIGHT,
    1 + 4 * 2,
    1 + 3 * len(lf.ENEMY_HEIGHTS),
)
N_STATES = int(np.prod(COMPONENT_SIZES))  # upper bound; most combinations never happen

_OFFSET = dict(zip(lf.FEATURE_GROUPS, accumulate(lf.FEATURE_GROUPS.values(), initial=0)))
_N_ROWS, _N_COLS = len(lf.SOLID_ROWS), len(lf.SOLID_COLS)
_FEET_ROW = lf.SOLID_ROWS.index(0)
_LEVEL = lf.ENEMY_HEIGHTS.index("level")


def _group(active: np.ndarray, name: str) -> np.ndarray:
    start = _OFFSET[name]
    return active[start:start + lf.FEATURE_GROUPS[name]]


def encode_state(obs: np.ndarray, jump_held: bool = False) -> Tuple[int, ...]:
    """The state key: one integer per entry of ``STATE_COMPONENTS``."""
    indices = lf.active_features(obs, jump_held)
    context = int(indices[0]) // lf.N_BASE
    active = np.zeros(lf.N_BASE, dtype=bool)
    active[indices - context * lf.N_BASE] = True

    speed = _SPEED_BIN[int(_group(active, "speed_x").argmax())]

    wall = 0
    solid = _group(active, "solid_tiles").reshape(_N_ROWS, _N_COLS)
    for column, distance in _WALL_BIN.items():
        tiles = solid[:, column - lf.SOLID_COLS[0]]
        if tiles[_FEET_ROW]:
            height = 1
            while height < _MAX_WALL_HEIGHT and tiles[_FEET_ROW - height]:
                height += 1
            wall = 1 + (distance - 1) * _MAX_WALL_HEIGHT + (height - 1)
            break

    pit = 0
    pits = _group(active, "pits")
    for column, distance in _PIT_BIN.items():
        if pits[column]:
            wide = pits[column:column + _WIDE_PIT].all() and column + _WIDE_PIT <= len(pits)
            pit = 1 + (distance - 1) * 2 + int(wide)
            break

    enemy = 0
    enemies = _group(active, "enemies").reshape(len(lf.ENEMY_HEIGHTS), -1)
    for column, distance in _ENEMY_BIN.items():
        heights = np.flatnonzero(enemies[:, column - lf.ENEMY_COLS[0]])
        if heights.size:
            # At the same distance, the one on Mario's level is the threat.
            height = _LEVEL if _LEVEL in heights else int(heights[0])
            enemy = 1 + (distance - 1) * len(lf.ENEMY_HEIGHTS) + height
            break

    return context, speed, wall, pit, enemy


def describe_state(state: Tuple[int, ...]) -> str:
    """Readable form of a state key, e.g. ``ground_ready run wall=none pit=1,wide enemy=none``."""
    context, speed, wall, pit, enemy = (int(value) for value in state)
    wall_text = pit_text = enemy_text = "none"
    if wall:
        distance, height = divmod(wall - 1, _MAX_WALL_HEIGHT)
        wall_text = f"{('1', '2', '3-4')[distance]},height{height + 1}"
    if pit:
        distance, wide = divmod(pit - 1, 2)
        pit_text = f"{('0', '1', '2', '3-4')[distance]},{'wide' if wide else 'narrow'}"
    if enemy:
        distance, height = divmod(enemy - 1, len(lf.ENEMY_HEIGHTS))
        enemy_text = f"{('0-1', '2', '3-4')[distance]},{lf.ENEMY_HEIGHTS[height]}"
    return (
        f"{lf.CONTEXTS[context]} {('still', 'walk', 'run')[speed]} "
        f"wall={wall_text} pit={pit_text} enemy={enemy_text}"
    )
