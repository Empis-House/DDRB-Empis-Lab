"""Named binary state features for ``linear_sarsa_fa``, computed from ``features_layers``.

The raw observation is a poor input for a linear model: tile codes are category numbers
scaled to 0-1, and a linear model cannot express "a pit is close AND Mario can jump now".
This module turns it into 0/1 features with readable names:

* The base features describe Mario's motion, the solid tiles around him, the pits ahead and
  the nearby enemies, all relative to Mario.
* Exactly one *jump context* is active at a time, and every base feature has one copy per
  context. The model is therefore a separate linear model per context, which is what lets the
  same obstacle be worth a jump on the ground and nothing in mid-air.

The engine starts a jump only on a new press, so holding jump on the ground does nothing. That
flag is not in the observation; the caller passes whether its previous action pressed jump.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .constants import (
    MARIO_H, MARIO_H_BIG, OBS_TILES_H, OBS_TILES_W, SCREEN_TILES_H, SCREEN_TILES_W, TILE_SIZE,
)

# Change this name whenever the features change: checkpoints store it and refuse to load otherwise.
FEATURE_SET = "ego_tiles_jump_context_v2"

# Layout of MarioEnv's features_layers vector (see MarioEnv._make_feature_obs).
_CELLS = OBS_TILES_H * OBS_TILES_W
_COLLIDER_START = 8 + 2 * _CELLS
_ENEMY_START = 8 + 3 * _CELLS
OBS_SIZE = _ENEMY_START + 4 * 5

# MarioEnv centres the window on Mario, see MarioEnv._tile_window.
_MARIO_COL = OBS_TILES_W // 2
_MARIO_ROW = OBS_TILES_H // 2

# Offsets relative to Mario: rows grow downwards, columns grow in the running direction.
SOLID_ROWS = tuple(range(-4, 4))
SOLID_COLS = tuple(range(-1, 7))
PIT_COLS = tuple(range(0, OBS_TILES_W - _MARIO_COL))
ENEMY_COLS = tuple(range(-1, 7))  # plus one "far" bin for 7-10 tiles ahead
ENEMY_FAR_LIMIT = 10
ENEMY_HEIGHTS = ("above", "level", "below")

CONTEXTS = ("ground_ready", "ground_jump_held", "air_rising", "air_falling")

_VX_EDGES = (-0.05, 0.05, 0.4, 0.8)      # fractions of run speed; walking speed is 0.6
_VX_NAMES = ("left", "still", "slow", "walk", "run")
_VY_EDGES = (1 / 3, 2 / 3)
_VY_NAMES = ("low", "mid", "high")


def _build_names() -> Tuple[List[str], Dict[str, int]]:
    groups = {
        "bias": ["bias"],
        "speed_x": [f"vx={name}" for name in _VX_NAMES],
        "speed_y": [f"|vy|={name}" for name in _VY_NAMES],
        "size": ["mario_big"],
        "solid_tiles": [f"solid[row{r:+d},col{c:+d}]" for r in SOLID_ROWS for c in SOLID_COLS],
        "pits": [f"pit[col{c:+d}]" for c in PIT_COLS],
        "enemies": [
            f"enemy[{height},{column}]"
            for height in ENEMY_HEIGHTS
            for column in (*(f"col{c:+d}" for c in ENEMY_COLS), "far")
        ],
        "enemy_motion": ["enemy_ahead_approaching"],
    }
    names = [name for group in groups.values() for name in group]
    return names, {group: len(members) for group, members in groups.items()}


BASE_FEATURE_NAMES, FEATURE_GROUPS = _build_names()
N_BASE = len(BASE_FEATURE_NAMES)
N_FEATURES = N_BASE * len(CONTEXTS)

_START: Dict[str, int] = {}
_position = 0
for _group, _size in FEATURE_GROUPS.items():
    _START[_group] = _position
    _position += _size
del _position, _group, _size

_SOLID_ROW_SLICE = slice(_MARIO_ROW + SOLID_ROWS[0], _MARIO_ROW + SOLID_ROWS[-1] + 1)
_SOLID_COL_SLICE = slice(_MARIO_COL + SOLID_COLS[0], _MARIO_COL + SOLID_COLS[-1] + 1)


def feature_name(index: int) -> str:
    """Readable name of a full feature index, e.g. ``ground_ready:pit[col+2]``."""
    context, base = divmod(int(index), N_BASE)
    return f"{CONTEXTS[context]}:{BASE_FEATURE_NAMES[base]}"


def active_features(obs: np.ndarray, jump_held: bool) -> np.ndarray:
    """Sorted indices (0..N_FEATURES-1) of the features equal to 1 for this observation."""
    obs = np.asarray(obs)
    if obs.shape != (OBS_SIZE,):
        raise ValueError(
            f"linear_sarsa_fa needs 'features_layers' observations of shape ({OBS_SIZE},), "
            f"got {obs.shape} (use obs_mode='features_layers')"
        )
    vx, vy, on_ground, big = float(obs[2]), float(obs[3]), obs[4] > 0.5, float(obs[7]) == 1.0

    base = [0]
    base.append(_START["speed_x"] + sum(vx >= edge for edge in _VX_EDGES))
    base.append(_START["speed_y"] + sum(abs(vy) >= edge for edge in _VY_EDGES))
    if big:
        base.append(_START["size"])

    collider = obs[_COLLIDER_START:_ENEMY_START].reshape(OBS_TILES_H, OBS_TILES_W) > 0.5
    solid = np.flatnonzero(collider[_SOLID_ROW_SLICE, _SOLID_COL_SLICE]) + _START["solid_tiles"]

    # The window reports solid ground below the map, so a pit looks like a deep floor. Mario's
    # height gives the absolute row, hence where the map really ends.
    height = MARIO_H_BIG if big else MARIO_H
    mario_row = int((float(obs[1]) * SCREEN_TILES_H * TILE_SIZE + height / 2) // TILE_SIZE)
    map_end = min(max(_MARIO_ROW + SCREEN_TILES_H - mario_row, 0), OBS_TILES_H)
    below = collider[_MARIO_ROW + 1:map_end, _MARIO_COL:]
    pits = np.flatnonzero(~below.any(axis=0)) + _START["pits"]

    enemies = set()
    ahead_dx = None
    for exists, dx, dy, direction in obs[_ENEMY_START:].reshape(5, 4).tolist():
        if exists < 0.5:
            break
        dx *= SCREEN_TILES_W
        dy *= SCREEN_TILES_H
        if dx >= 0 and dx <= ENEMY_FAR_LIMIT and (ahead_dx is None or dx < ahead_dx):
            ahead_dx = dx
            approaching = direction < 0
        column = int(np.floor(dx + 0.5))
        if ENEMY_COLS[0] <= column <= ENEMY_COLS[-1]:
            column_index = column - ENEMY_COLS[0]
        elif ENEMY_COLS[-1] < column <= ENEMY_FAR_LIMIT:
            column_index = len(ENEMY_COLS)
        else:
            continue
        height_index = 0 if dy < -1 else 2 if dy > 1 else 1
        enemies.add(
            _START["enemies"] + height_index * (len(ENEMY_COLS) + 1) + column_index
        )
    tail = sorted(enemies)
    if ahead_dx is not None and approaching:
        tail.append(_START["enemy_motion"])

    if on_ground:
        context = 1 if jump_held else 0
    else:
        context = 2 if vy < 0 else 3
    indices = np.concatenate([
        np.asarray(base, dtype=np.intp), solid, pits, np.asarray(tail, dtype=np.intp)
    ])
    return indices + context * N_BASE
