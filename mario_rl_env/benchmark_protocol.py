"""Shared protocol for local and legacy NES-compatible Mario environments."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym

from .constants import MAX_STEPS_PER_EPISODE, HORIZONTAL_STUCK_STEPS


PROTOCOL_VERSION = "mario-rl-benchmark-v1"
ACTION_MEANINGS = (
    "NOOP",
    "RIGHT",
    "LEFT",
    "JUMP",
    "RIGHT_JUMP",
    "LEFT_JUMP",
    "RUN_RIGHT",
    "RUN_RIGHT_JUMP",
)

# JoypadSpace button names corresponding positionally to the custom simulator's
# ACTION_MAP. SMB uses A for jump and B for run.
GYM_JOYPAD_ACTIONS = (
    ("NOOP",),
    ("right",),
    ("left",),
    ("A",),
    ("right", "A"),
    ("left", "A"),
    ("right", "B"),
    ("right", "A", "B"),
)

DOMAINS_ROOT = Path(__file__).resolve().parents[1] / "Super_Mario_Brothers_Maps" / "Domains"

PROTOCOL_METADATA = {
    "name": PROTOCOL_VERSION,
    "action_meanings": list(ACTION_MEANINGS),
    "frames_per_action": 1,
    "max_episode_steps": MAX_STEPS_PER_EPISODE,
    "horizontal_stuck_steps": HORIZONTAL_STUCK_STEPS,
    "progress_unit": "horizontal tile widths advanced (the first step is the zero point)",
    "progress_reward_per_new_tile": 1.0,
    "coin_reward": 2.0,
    "death_penalty": -15.0,
    "win_bonus": 100.0,
    "step_penalty": -0.01,
}


def protocol_metadata(frame_skip: int = 1) -> dict:
    """PROTOCOL_METADATA with the agent-side frame skip made explicit.

    Rules (episode limit, stuck limit, progress, rewards) are always measured in
    engine frames; ``frame_skip`` only changes how many frames one decision spans.
    """
    metadata = dict(PROTOCOL_METADATA)
    metadata["frames_per_action"] = int(frame_skip)
    if int(frame_skip) != 1:
        metadata["frame_skip_semantics"] = (
            "each action is repeated for frames_per_action engine frames with rewards summed; "
            "episode limits, stuck detection and progress are still counted in engine frames"
        )
    return metadata


class BenchmarkProtocolWrapper(gym.Wrapper):
    """Normalize actions' experiment metrics while retaining backend physics.

    The wrapper uses horizontal tile widths as the common progress unit:
    local-engine tiles are 64 px wide; NES tiles are 16 px wide. It does not
    change an environment's movement, collision, enemy, or level rules.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        backend: str,
        max_episode_steps: int = MAX_STEPS_PER_EPISODE,
        horizontal_stuck_steps: int = HORIZONTAL_STUCK_STEPS,
        seed: Optional[int] = None,
        auto_render: bool = False,
        level_id: Optional[str] = None,
    ) -> None:
        super().__init__(env)
        if backend not in {"custom", "local", "nes"}:
            raise ValueError(f"Unsupported benchmark backend: {backend}")
        if not hasattr(env.action_space, "n") or env.action_space.n != len(ACTION_MEANINGS):
            raise ValueError(
                f"Benchmark environments must expose {len(ACTION_MEANINGS)} discrete actions"
            )
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        if horizontal_stuck_steps <= 0:
            raise ValueError("horizontal_stuck_steps must be positive")

        self.backend = backend
        self.max_episode_steps = int(max_episode_steps)
        self.horizontal_stuck_steps = int(horizontal_stuck_steps)
        self._seed = seed
        self._auto_render = auto_render
        self.level_id = level_id
        self._episode_index = 0
        self._steps = 0
        self._start_x: Optional[float] = None
        self._max_progress = 0.0
        self._coins = 0
        self._total_reward = 0.0
        self._furthest_x: Optional[float] = None
        self._horizontal_stuck_steps = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is None and self._seed is not None:
            seed = self._seed + self._episode_index
        self._episode_index += 1
        observation, info = self.env.reset(seed=seed, options=options)
        self._steps = 0
        self._start_x = None
        self._max_progress = 0.0
        self._coins = 0
        self._total_reward = 0.0
        self._furthest_x = None
        self._horizontal_stuck_steps = 0
        info = dict(info)
        info["benchmark"] = {
            "protocol": PROTOCOL_VERSION,
            "backend": self.backend,
            "actions": list(ACTION_MEANINGS),
            "level_id": self.level_id,
        }
        return observation, info

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside the shared benchmark action space")

        observation, native_reward, terminated, truncated, raw_info = self.env.step(action)
        info = dict(raw_info)
        x_position = self._read_x_position(info)
        if self._start_x is None:
            self._start_x = x_position
        if self._furthest_x is None:
            self._furthest_x = x_position
        if x_position > self._furthest_x:
            self._furthest_x = x_position
            self._horizontal_stuck_steps = 0
        else:
            self._horizontal_stuck_steps += 1
        stuck_horizontally = (
            self._horizontal_stuck_steps >= self.horizontal_stuck_steps
        )
        stuck_horizontally = bool(
            stuck_horizontally
            or info.get("stuck_horizontally", False)
        )
        progress = max(0.0, (x_position - self._start_x) / self._pixels_per_tile)
        previous_max = self._max_progress
        self._max_progress = max(previous_max, progress)

        coin_count = info.get("coins")
        coin_delta = 0
        if coin_count is not None:
            coin_delta = max(0, int(coin_count) - self._coins)
            self._coins = max(self._coins, int(coin_count))

        episode_info = info.get("episode", {})
        won = bool(
            info.get("won")
            or info.get("flag_get")
            or info.get("clear")
            or (isinstance(episode_info, dict) and episode_info.get("won"))
        )
        died = bool(info.get("died") or info.get("death"))
        if terminated and not won and not died:
            died = True
        terminated = bool(terminated or won or died)
        self._steps += 1
        truncated = bool(
            (
                truncated
                or stuck_horizontally
                or self._steps >= self.max_episode_steps
            ) and not terminated
        )

        reward = max(0.0, self._max_progress - previous_max)
        reward += 2.0 * coin_delta
        reward -= 0.01
        if won:
            reward += 100.0
        elif died:
            reward -= 15.0
        self._total_reward += reward

        info.update({
            "backend": self.backend,
            "level_id": self.level_id,
            "native_reward": float(native_reward),
            "benchmark_reward": float(reward),
            "progress_tiles": float(progress),
            "progress_max_tiles": float(self._max_progress),
            "mario_x": float(progress),
            "coins": self._coins,
            "won": won,
            "died": died,
            "step": self._steps,
            "stuck_horizontally": stuck_horizontally,
        })
        if terminated or truncated:
            normalized_episode = dict(episode_info) if isinstance(episode_info, dict) else {}
            normalized_episode.update({
                "total_reward": self._total_reward,
                "steps": self._steps,
                "coins": self._coins,
                "max_x": float(self._max_progress),
                # Same value under both names: the experiment store reads the first,
                # the benchmark reports the second.
                "progress_max_tiles": float(self._max_progress),
                "max_progress_tiles": float(self._max_progress),
                "won": won,
                "died": died,
                "termination_reason": (
                    "win" if won
                    else "death" if died
                    else "horizontal_stuck" if stuck_horizontally
                    else "truncated"
                ),
                "stuck_horizontally": stuck_horizontally,
                "level_id": self.level_id,
            })
            info["episode"] = normalized_episode
        if self.backend == "nes" and self._auto_render:
            self.env.render()
        return observation, float(reward), terminated, truncated, info

    def set_auto_render(self, enabled: bool) -> None:
        if self.backend == "nes":
            self._auto_render = bool(enabled)
        setter = getattr(self.env, "set_auto_render", None)
        if setter is not None:
            setter(enabled)

    @property
    def _pixels_per_tile(self) -> int:
        return 16 if self.backend == "nes" else 64

    def _read_x_position(self, info: dict) -> float:
        key = "x_pos" if self.backend == "nes" else "mario_x"
        if key not in info:
            raise KeyError(
                f"{self.backend} environment info is missing required progress field {key!r}"
            )
        return float(info[key])


class FrameSkipWrapper(gym.Wrapper):
    """Repeat each action for ``frame_skip`` engine frames and sum the rewards.

    It wraps a :class:`BenchmarkProtocolWrapper`, so the protocol's per-frame
    bookkeeping (episode step limit, horizontal-stuck counter, progress, coins)
    still runs once per engine frame and the benchmark rules do not change. The
    repeat stops early on ``terminated`` or ``truncated``. The last frame and its
    info are returned; ``info["frames_executed"]`` is how many engine frames this
    decision actually consumed (1..frame_skip) and ``info["step"]`` /
    ``info["episode"]["steps"]`` stay in engine frames.
    """

    def __init__(self, env: gym.Env, frame_skip: int) -> None:
        super().__init__(env)
        if int(frame_skip) < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.frame_skip = int(frame_skip)

    def step(self, action: int):
        total_reward = 0.0
        native_total = 0.0
        frames = 0
        observation = info = None
        terminated = truncated = False
        for _ in range(self.frame_skip):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            native_total += float(info.get("native_reward", 0.0))
            frames += 1
            if terminated or truncated:
                break
        info = dict(info)
        info["benchmark_reward"] = total_reward
        info["native_reward"] = native_total
        info["frames_executed"] = frames
        info["frame_skip"] = self.frame_skip
        return observation, total_reward, terminated, truncated, info

    def set_auto_render(self, enabled: bool) -> None:
        setter = getattr(self.env, "set_auto_render", None)
        if setter is not None:
            setter(enabled)

    def __getattr__(self, name: str):
        # Expose protocol attributes (backend, level_id, ...) of the wrapped env.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env, name)


def _with_frame_skip(env: BenchmarkProtocolWrapper, frame_skip: int) -> gym.Env:
    frame_skip = int(frame_skip)
    if frame_skip < 1:
        raise ValueError("frame_skip must be a positive integer")
    return env if frame_skip == 1 else FrameSkipWrapper(env, frame_skip)


def make_custom_env(
    map_path: Any,
    *,
    render_mode: Optional[str] = None,
    fps: int = 60,
    obs_mode: str = "rgb",
    seed: Optional[int] = None,
    frame_skip: int = 1,
) -> BenchmarkProtocolWrapper:
    from .env import MarioEnv
    from .tilemap import parse_tilemap

    tilemap = parse_tilemap(map_path)
    identity = {
        "shape": list(tilemap.tiles.shape),
        "enemy_spawns": tilemap.enemy_spawns,
        "enemy_entities": [
            (spawn.col, spawn.row, spawn.kind)
            for spawn in tilemap.enemy_entities or ()
        ],
    }
    digest = hashlib.sha256(tilemap.tiles.tobytes())
    digest.update(json.dumps(identity, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    return _with_frame_skip(BenchmarkProtocolWrapper(
        MarioEnv(map_path=tilemap, obs_mode=obs_mode, render_mode=render_mode, fps=fps),
        backend="custom",
        seed=seed,
        level_id=f"custom:{digest.hexdigest()}",
    ), frame_skip)


def make_classic_env(
    stage: str,
    *,
    render_mode: Optional[str] = None,
    seed: Optional[int] = None,
    frame_skip: int = 1,
    obs_mode: str = "rgb",
) -> BenchmarkProtocolWrapper:
    if re.fullmatch(r"\d+-\d+", stage):
        filename = f"mario-{stage}.txt"
    elif re.fullmatch(r"gen[-_]n-\d+_[A-Za-z0-9]+", stage):
        filename = f"{stage}.txt"
    else:
        raise ValueError(
            f"Stage must have the form WORLD-STAGE or gen_n-WORLD_LEVEL, got {stage!r}"
        )

    manifest_path = DOMAINS_ROOT / "domains_manifest.json"
    with manifest_path.open(encoding="utf-8") as manifest_file:
        domains = json.load(manifest_file)
    matches = [
        (domain, filename)
        for domain, files in domains.items()
        if filename in files
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one fixed-domain map for stage {stage!r} in {manifest_path}"
        )
    domain, map_filename = matches[0]
    map_path = DOMAINS_ROOT / domain / map_filename
    if not map_path.is_file():
        raise FileNotFoundError(f"Fixed-domain map does not exist: {map_path}")

    from .env import MarioEnv

    env = MarioEnv(map_path=str(map_path), obs_mode=obs_mode, render_mode=render_mode)
    return _with_frame_skip(BenchmarkProtocolWrapper(
        env,
        backend="local",
        seed=seed,
        level_id=f"domains:{domain}/{map_filename}",
    ), frame_skip)
