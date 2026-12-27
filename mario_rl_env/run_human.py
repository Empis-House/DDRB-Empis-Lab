"""
run_human.py – Play the Mario level as a human via keyboard.

Controls
--------
  Arrow RIGHT / D  →  walk right
  Arrow LEFT  / A  →  walk left
    Arrow DOWN / S   →  enter rare red/blue pipe (when standing on it)
  Z / Space        →  jump
  X / Shift        →  run (hold with direction)
  R                →  restart episode (free play and menus)
  F3               →  show / hide debug data
  Q / Esc          →  quit

The menus can also be used with the mouse.

Usage
-----
  python run_human.py                          (opens the selector: Domains levels or infinite run)
  python run_human.py --levels 1-1 4-2 gen_n-2_A
  python run_human.py --domain underground
  python run_human.py --list-levels
  python run_human.py path/to/map.txt
    python run_human.py --infinite --api-url http://localhost:8000 --instance-id 1 --agent-name player1
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import sys
import os
import json
import random
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

if TYPE_CHECKING:
    import pandas as pd

# ensure local imports work when running directly
sys.path.insert(0, os.path.dirname(__file__))

try:
    from .constants import FPS
except ImportError:
    from constants import FPS

try:
    from mario_rl_env.artifact_registry import ArtifactRegistry, DEFAULT_REGISTRY_PATH, ExecutionConfig
except ImportError:
    from artifact_registry import ArtifactRegistry, DEFAULT_REGISTRY_PATH, ExecutionConfig

_REGISTRY: Optional[ArtifactRegistry] = None
_LOW_TIME_SECONDS = 15.0  # the clock turns red


def _get_registry() -> ArtifactRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ArtifactRegistry(DEFAULT_REGISTRY_PATH)
    return _REGISTRY


def _default_preview_map_path() -> str:
    return str(
        Path(__file__).resolve().parent.parent
        / "Super_Mario_Brothers_Maps"
        / "Processed"
        / "mario-1-1.txt"
    )


_DOMAINS_DIR = Path(__file__).resolve().parent.parent / "Super_Mario_Brothers_Maps" / "Domains"


@dataclass(frozen=True)
class DomainLevel:
    """One map registered in Domains/domains_manifest.json."""

    domain: str
    filename: str

    @property
    def name(self) -> str:
        return Path(self.filename).stem.removeprefix("mario-")

    @property
    def path(self) -> str:
        return str(_DOMAINS_DIR / self.domain / self.filename)

    @property
    def level_id(self) -> str:
        # Same label the agents' experiments store with each episode.
        return f"domains:{self.domain}/{self.filename}"


def _domain_levels() -> List[DomainLevel]:
    manifest = json.loads((_DOMAINS_DIR / "domains_manifest.json").read_text(encoding="utf-8"))
    return [DomainLevel(domain, name) for domain, names in manifest.items() for name in names]


def _resolve_levels(names: List[str], domains: List[str]) -> List[DomainLevel]:
    """Turn --levels/--domain values into levels, in the order given and without repeats."""
    available = _domain_levels()
    by_name = {level.name.lower(): level for level in available}
    selected: List[DomainLevel] = []
    for raw in (part for value in names for part in value.replace(",", " ").split()):
        key = raw.lower().removesuffix(".txt").removeprefix("mario-")
        if key not in by_name:
            raise ValueError(
                f"unknown level {raw!r}; available: {', '.join(level.name for level in available)}"
            )
        selected.append(by_name[key])
    for domain in domains:
        matches = [level for level in available if domain in ("all", level.domain)]
        if not matches:
            known = dict.fromkeys(level.domain for level in available)
            raise ValueError(f"unknown domain {domain!r}; available: all, {', '.join(known)}")
        selected.extend(matches)
    return list(dict.fromkeys(selected))


def _level_preview(level: DomainLevel, width: int, height: int) -> Any:
    """Miniature of the whole map, as large as fits in the given size."""
    import pygame
    from constants import COL_SKY
    from renderer import TILE_COLORS
    from tilemap import TileType, parse_tilemap

    tiles = parse_tilemap(level.path).tiles
    rows, cols = tiles.shape
    image = pygame.Surface((cols, rows))
    image.fill(COL_SKY)
    for row, col in zip(*tiles.nonzero()):
        image.set_at((int(col), int(row)), TILE_COLORS.get(TileType(int(tiles[row, col])), COL_SKY))
    scale = min(width / cols, height / rows)
    return pygame.transform.scale(image, (max(1, int(cols * scale)), max(1, int(rows * scale))))


def _select_levels_ui(levels: List[DomainLevel]) -> Optional[List[DomainLevel]]:
    """Let the player tick levels in a window. Returns [] for the infinite run, None on quit."""
    try:
        import pygame
    except ImportError:
        print("pygame is required.  Install with: pip install pygame")
        sys.exit(1)
    import ui

    domains = list(dict.fromkeys(level.domain for level in levels))
    columns = [[level for level in levels if level.domain == domain] for domain in domains]
    margin, gap, row_height, top = 28, 16, 42, 150
    column_width = max(270, (900 - 2 * margin - gap * (len(columns) - 1)) // len(columns))
    width = 2 * margin + column_width * len(columns) + gap * (len(columns) - 1)
    list_bottom = top + row_height * max(len(column) for column in columns)
    preview = pygame.Rect(margin, list_bottom + 26, width - 2 * margin, 118)
    footer = preview.bottom + 18
    height = footer + 48 + 58

    headers = [
        pygame.Rect(margin + c * (column_width + gap), top - 42, column_width, 34)
        for c in range(len(columns))
    ]
    rows = {
        (c, r): pygame.Rect(headers[c].x, top + r * row_height, column_width, row_height - 6)
        for c, column in enumerate(columns) for r in range(len(column))
    }
    all_button = pygame.Rect(width - margin - 170, 26, 170, 40)
    quit_button = pygame.Rect(margin, footer, 130, 46)
    infinite_button = pygame.Rect(quit_button.right + 14, footer, 230, 46)
    play_button = pygame.Rect(width - margin - 250, footer, 250, 46)

    pygame.init()
    try:
        screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Mario RL - Select levels")
        clock = pygame.time.Clock()
        chosen: set[DomainLevel] = set()
        previews: Dict[DomainLevel, Any] = {}
        col = row = 0

        def toggle(group: List[DomainLevel]) -> None:
            if chosen.issuperset(group):
                chosen.difference_update(group)
            else:
                chosen.update(group)

        def picked() -> List[DomainLevel]:
            return [level for level in levels if level in chosen] or [columns[col][row]]

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.MOUSEMOTION:
                    col, row = next(
                        (cell for cell, rect in rows.items() if rect.collidepoint(event.pos)),
                        (col, row),
                    )
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if quit_button.collidepoint(event.pos):
                        return None
                    if infinite_button.collidepoint(event.pos):
                        return []
                    if play_button.collidepoint(event.pos):
                        return picked()
                    if all_button.collidepoint(event.pos):
                        toggle(levels)
                    for c, header in enumerate(headers):
                        if header.collidepoint(event.pos):
                            toggle(columns[c])
                    for (c, r), rect in rows.items():
                        if rect.collidepoint(event.pos):
                            col, row = c, r
                            toggle([columns[c][r]])
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return None
                if event.key == pygame.K_i:
                    return []
                if event.key == pygame.K_RETURN:
                    return picked()
                if event.key == pygame.K_RIGHT:
                    col = (col + 1) % len(columns)
                elif event.key == pygame.K_LEFT:
                    col = (col - 1) % len(columns)
                elif event.key == pygame.K_DOWN:
                    row += 1
                elif event.key == pygame.K_UP:
                    row -= 1
                elif event.key == pygame.K_SPACE:
                    toggle([columns[col][row]])
                elif event.key == pygame.K_d:
                    toggle(columns[col])
                elif event.key == pygame.K_a:
                    toggle(levels)
                if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    row = min(row, len(columns[col]) - 1)
                else:
                    row %= len(columns[col])

            mouse = pygame.mouse.get_pos()
            screen.fill(ui.BG)
            ui.text(screen, "SELECT LEVELS", (margin, 20), 32, bold=True)
            ui.text(screen, f"{len(chosen)} of {len(levels)} selected", (margin, 62), 16,
                    ui.ACCENT if chosen else ui.MUTED)
            ui.button(screen, all_button, "CLEAR ALL" if chosen.issuperset(levels) else "SELECT ALL",
                      "A", hover=all_button.collidepoint(mouse))

            for c, header in enumerate(headers):
                hot = header.collidepoint(mouse)
                ui.text(screen, domains[c].upper(), (header.x + 4, header.centery), 18,
                        ui.TEXT if hot else ui.BLUE, True, "midleft")
                count = sum(level in chosen for level in columns[c])
                ui.text(screen, f"{count}/{len(columns[c])}", (header.right - 8, header.centery), 15,
                        ui.MUTED, anchor="midright")
            for (c, r), rect in rows.items():
                level = columns[c][r]
                focused, ticked = (c, r) == (col, row), level in chosen
                ui.box(screen, rect, ui.FOCUS if focused else ui.PANEL,
                       ui.BLUE if focused else None, radius=8)
                check = pygame.Rect(rect.x + 11, rect.centery - 9, 18, 18)
                ui.box(screen, check, ui.GREEN if ticked else ui.FIELD,
                       None if ticked else ui.MUTED, radius=4)
                if ticked:
                    pygame.draw.lines(screen, ui.INK, False, [
                        (check.x + 4, check.y + 9), (check.x + 8, check.y + 13), (check.x + 14, check.y + 5),
                    ], 3)
                ui.text(screen, level.name, (check.right + 12, rect.centery), 19,
                        ui.GREEN if ticked else ui.TEXT, anchor="midleft", width=rect.w - 52)

            level = columns[col][row]
            if level not in previews:
                previews[level] = _level_preview(level, preview.w - 24, preview.h - 46)
            ui.box(screen, preview, ui.PANEL, None)
            ui.text(screen, f"{level.name}  ({level.domain})", (preview.x + 12, preview.y + 9), 15, ui.MUTED)
            image = previews[level]
            screen.blit(image, image.get_rect(center=(preview.centerx, preview.y + 34 + (preview.h - 46) // 2)))

            play = f"PLAY {len(chosen)} LEVELS" if len(chosen) > 1 else f"PLAY {picked()[0].name}"
            ui.button(screen, quit_button, "QUIT", "ESC", hover=quit_button.collidepoint(mouse))
            ui.button(screen, infinite_button, "INFINITE RUN", "I", hover=infinite_button.collidepoint(mouse))
            ui.button(screen, play_button, play, "ENTER", True, play_button.collidepoint(mouse))
            ui.key_hints(screen, [("ARROWS", "move"), ("SPACE", "tick"), ("D", "whole domain")],
                         (margin, height - 38), width // 2)
            ui.text(screen, "Infinite run needs the world generation API",
                    (width - margin, height - 26), 14, ui.MUTED, anchor="midright")
            pygame.display.flip()
            clock.tick(60)
    finally:
        pygame.quit()


class WorldGenerationApiClient:
    """Thin client for the world generation HTTP API used by infinite mode."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._closed = threading.Event()

    def close(self) -> None:
        """Make pending waits fail, so quitting does not hang on unfinished jobs."""
        self._closed.set()

    def _check_open(self) -> None:
        if self._closed.is_set():
            raise RuntimeError("World generation client was closed")

    def wait_until_ready(self, retries: int = 10, delay: float = 1.0) -> None:
        root_url = f"{self.base_url}/"
        for attempt in range(1, retries + 1):
            self._check_open()
            try:
                request = Request(root_url, headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=5) as response:
                    if response.status == 200:
                        return
            except Exception:
                if attempt == retries:
                    raise RuntimeError(f"API did not become ready at {root_url}")
                time.sleep(delay)

    def post(self, path: str, payload: dict) -> dict:
        self._check_open()
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request) as response:
                return json.load(response)
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"API request failed: {exc.code} {exc.reason} {message}")
        except URLError as exc:
            raise RuntimeError(f"API connection failed: {exc.reason}")

    def get(self, path: str) -> dict:
        self._check_open()
        url = f"{self.base_url}{path}"
        request = Request(url, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request) as response:
                return json.load(response)
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"API request failed: {exc.code} {exc.reason} {message}")
        except URLError as exc:
            raise RuntimeError(f"API connection failed: {exc.reason}")

    def wait_for_job_result(
        self,
        job_id: str,
        poll_interval: float = 0.5,
        timeout: float = 600.0,
    ) -> dict:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._check_open()
            status = self.get(f"/jobs/{job_id}")
            job_status = str(status.get("status", "unknown"))
            if job_status in {"completed", "failed"}:
                result_response = self.get(f"/jobs/{job_id}/result")
                if result_response.get("status") == "failed":
                    raise RuntimeError(result_response.get("error") or f"Generation job {job_id} failed")
                result = result_response.get("result")
                if not isinstance(result, dict):
                    raise RuntimeError(f"Generation job {job_id} completed without a result")
                return result
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for generation job {job_id}")
            time.sleep(max(0.0, float(poll_interval)))

    def create_instance(
        self,
        function: str = "Performance_KL_Progression",
        alphas: Optional[list] = None,
        variety_domains: Optional[list] = None,
        grid_points: Optional[list] = None,
        instance_id: Optional[str] = None,
    ) -> str:
        if alphas is None:
            alphas = [0.0, 0.1]
        if variety_domains is None:
            variety_domains = ["overworld", "underground", "athletic"]
        if grid_points is None:
            grid_points = [[0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0]]
        if instance_id is None:
            instance_id = f"human-{uuid.uuid4().hex[:12]}"

        response = self.post(
            "/instances",
            {
                "function": function,
                "alphas": alphas,
                "variety_domains": variety_domains,
                "grid_points": grid_points,
                "instance_id": instance_id,
            },
        )
        return str(response.get("instance_id", instance_id))

    def generate_mapping(self, instance_id: str, request_payload: dict) -> None:
        payload = {
            "queue_lane": "human",
            "workflow": "live_pool",
            "split": "live",
            "run_id": request_payload.get("run_id"),
            "example_code": request_payload.get("example_code", ['1-1','1-2','1-3','2-1','3-1','3-3','4-1','4-2','5-1','5-3','6-1','6-2','6-3','7-1','8-1']),
            "Level_Len": request_payload.get("Level_Len",60),
            "module": request_payload.get("module", request_payload.get("Level_Len", 40)),
            "batch_size": request_payload.get("batch_size", 1),
            "epochs": request_payload.get("epochs", 30),
            "use_grammar_degree_grid": request_payload.get("use_grammar_degree_grid", True),
            "grammar_min_degree": request_payload.get("grammar_min_degree", 2),
            "grammar_end_out_degree": request_payload.get("grammar_end_out_degree", 2),
            "grammar_bulk_repeats": request_payload.get("grammar_bulk_repeats", 1),
            "grammar_max_attempts": request_payload.get("grammar_max_attempts", 256),
        }
        job = self.post(f"/instances/{instance_id}/generate_mapping/jobs", payload)
        job_id = job.get("job_id")
        if not job_id:
            raise RuntimeError("API did not return a job_id for generate_mapping")
        self.wait_for_job_result(str(job_id))

    def fetch_levels(
        self,
        instance_id: str,
        agent_name: str,
        request_payload: dict,
        batch_size: int = 1,
        priority: int = 0,
        difficulty: Optional[str] = None,
        refill_threshold: int = 4,
    ) -> Dict[str, Any]:
        """Pull up to `batch_size` levels in a single round-trip (reduces the number
        of HTTP calls needed to keep the prefetch queue warm vs. one call per level)."""
        try:
            from world_generation.level_formats import rows_to_tilemap
        except ImportError:
            import pandas as pd

            def rows_to_tilemap(rows):
                return pd.DataFrame(rows)

        payload = {
            "agent_name": agent_name,
            "request": request_payload,
            "batch_size": max(1, int(batch_size or 1)),
            "priority": priority,
            "queue_lane": "human",
            "workflow": "live_pool",
            "split": "live",
            "refill_threshold": max(1, int(refill_threshold or 1)),
        }
        if difficulty is not None:
            payload["difficulty"] = str(difficulty)

        job = self.post(f"/instances/{instance_id}/pool_manager/jobs", payload)
        job_id = job.get("job_id")
        if not job_id:
            raise RuntimeError("API did not return a job_id for pool_manager")
        response = self.wait_for_job_result(str(job_id))
        tilemaps = response.get("tilemaps") or []
        if not tilemaps and response.get("tilemap") is not None:
            tilemaps = [response["tilemap"]]
        return {
            "tilemaps": [rows_to_tilemap(rows) for rows in tilemaps],
            "generation": int(response.get("generation", 0)),
        }


class LevelStreamBuffer:
    """Client-side queue of generated levels, refilled from pool_manager."""

    _MAX_DEAD_LETTERS = 50
    _RETRY_BACKOFF_SECONDS = 1.0

    def __init__(
        self,
        api_client: WorldGenerationApiClient,
        instance_id: str,
        agent_name: str,
        request_payload: dict,
        prefetch_levels: int,
        priority: int = 0,
        difficulty: Optional[str] = None,
    ):
        self.api_client = api_client
        self.instance_id = instance_id
        self.agent_name = agent_name
        self.request_payload = request_payload
        self.prefetch_levels = max(1, int(prefetch_levels))
        self.priority = priority
        self.difficulty = str(difficulty) if difficulty is not None else None
        # Fetch several levels per HTTP round-trip instead of one-per-request: cuts
        # the number of pool_manager calls needed to keep the queue warm roughly
        # by a factor of fetch_chunk_size.
        self.fetch_chunk_size = max(1, min(4, self.prefetch_levels))
        self._queue = deque()
        self._pending: deque[Future] = deque()
        self._pending_count = 0
        self._generation: Optional[int] = None
        self._executor = ThreadPoolExecutor(max_workers=max(1, min(4, self.prefetch_levels)))
        self._dead_letters: deque = deque(maxlen=self._MAX_DEAD_LETTERS)
        self._next_retry_at = 0.0

    def _accept_result(self, result: Dict[str, Any]) -> None:
        generation = int(result.get("generation", 0))
        tilemaps = result.get("tilemaps", [])
        if self._generation is None or generation > self._generation:
            self._generation = generation
            self._queue.clear()
        elif generation < self._generation:
            return
        for tilemap in tilemaps:
            self._queue.append({"tilemap": tilemap, "generation": generation})

    def _submit_fetch(self) -> None:
        if time.monotonic() < self._next_retry_at:
            return
        chunk = self.fetch_chunk_size
        self._pending.append(
            self._executor.submit(
                self.api_client.fetch_levels,
                self.instance_id,
                self.agent_name,
                self.request_payload,
                chunk,
                self.priority,
                difficulty=self.difficulty,
                refill_threshold=max(4, self.prefetch_levels),
            )
        )
        self._pending_count += chunk

    def _record_dead_letter(self, exc: Exception) -> None:
        # Capture failed fetches instead of silently dropping them, and back off
        # briefly so a stuck/unhealthy API isn't hammered with immediate retries.
        self._dead_letters.append({
            "agent_name": self.agent_name,
            "reason": str(exc),
            "at": time.time(),
        })
        self._next_retry_at = time.monotonic() + self._RETRY_BACKOFF_SECONDS

    def _drain_ready(self) -> None:
        ready_count = 0
        for future in self._pending:
            if future.done():
                ready_count += 1
            else:
                break

        for _ in range(ready_count):
            future = self._pending.popleft()
            self._pending_count = max(0, self._pending_count - self.fetch_chunk_size)
            try:
                self._accept_result(future.result())
            except Exception as exc:
                self._record_dead_letter(exc)

    def _wait_for_next(self):
        if not self._pending:
            self._submit_fetch()
        if not self._pending:
            return  # still in backoff window; nothing in flight to wait on
        future = self._pending.popleft()
        self._pending_count = max(0, self._pending_count - self.fetch_chunk_size)
        try:
            self._accept_result(future.result())
        except Exception as exc:
            self._record_dead_letter(exc)

    def refill(self, min_size: int = 1) -> None:
        self._drain_ready()
        target = max(int(min_size), self.prefetch_levels)
        while len(self._queue) + self._pending_count < target:
            before = len(self._pending)
            self._submit_fetch()
            if len(self._pending) == before:
                break  # in backoff window; avoid spinning

    def pop_next(self) -> "pd.DataFrame":
        self._drain_ready()
        if not self._queue:
            self.refill(min_size=1)
            self._drain_ready()
        if not self._queue:
            self._wait_for_next()
        if not self._queue:
            reason = self._dead_letters[-1]["reason"] if self._dead_letters else "no levels returned"
            raise RuntimeError(
                f"No levels available for {self.agent_name} after "
                f"{len(self._dead_letters)} fetch failure(s): {reason}"
            )
        return self._queue.popleft()["tilemap"]

    def dead_letters(self) -> List[Dict[str, Any]]:
        return list(self._dead_letters)

    def has_ready(self) -> bool:
        """Whether ``pop_next`` would return a level without waiting for it."""
        self._drain_ready()
        return bool(self._queue)

    def size(self) -> int:
        self._drain_ready()
        return len(self._queue) + self._pending_count

    def latest_generation(self) -> Optional[int]:
        self._drain_ready()
        return self._generation

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


# The camera stops at the end of the map when 19 tiles are left ahead of Mario
# (26 on screen, 7 of them behind him), so the next chunk must be there before.
_MIN_APPEND_TRIGGER_TILES = 22
# Mario wins, which ends his life, 4 tiles before the end of the map.
_LAST_TILES_TO_APPEND = 8


@dataclass
class InfiniteLane:
    alpha: float
    instance_id: str
    stream: LevelStreamBuffer
    agent_name_suffix: str
    game_state: Optional[Any] = None
    chunks_appended: int = 0
    tiles_appended: int = 0


@dataclass
class HoldHudResult:
    action: str
    text: str = ""


def _normalize_alpha_schedule(alpha_schedule: Optional[List[float]]) -> List[float]:
    """Return sorted unique alpha values with a safe default."""
    if not alpha_schedule:
        return [0.0, 0.05, 0.1]
    dedup = sorted({float(a) for a in alpha_schedule})
    return dedup if dedup else [0.0, 0.05, 0.1]


def _full_interval_alpha_schedule(step: float = 0.05) -> List[float]:
    """Build [0, 1] alpha schedule with constant spacing used by pipe routing."""
    step = max(0.01, min(1.0, float(step)))
    points = [0.0]
    x = 0.0
    while x + step < 1.0:
        x += step
        points.append(round(x, 6))
    if points[-1] != 1.0:
        points.append(1.0)
    return points


def _alpha_window(alpha: float, window_size: float = 0.1) -> List[float]:
    """Return a clamped [low, high] alpha window on [0, 1] with target width."""
    width = max(0.0, float(window_size))
    center = min(1.0, max(0.0, float(alpha)))
    half = width / 2.0

    low = center - half
    high = center + half

    if low < 0.0:
        high = min(1.0, high - low)
        low = 0.0
    if high > 1.0:
        low = max(0.0, low - (high - 1.0))
        high = 1.0

    return [float(low), float(high)]


def _build_stream_request_payload(
    base_request_payload: dict,
    alpha: float,
    alpha_window_size: float,
) -> dict:
    from example_curriculum import DEFAULT_WINDOW, examples_for_alpha

    payload = dict(base_request_payload or {})
    window = int(payload.pop("examples_per_world", DEFAULT_WINDOW))
    if payload.get("example_code"):
        payload["example_code"] = examples_for_alpha(payload["example_code"], alpha, window)
    payload["target_alpha"] = float(alpha)
    payload["alpha_window_size"] = max(0.0, float(alpha_window_size))
    payload["alpha_window"] = _alpha_window(alpha, alpha_window_size)
    return payload


def _build_alpha_streams(
    api_client: WorldGenerationApiClient,
    agent_name: str,
    base_request_payload: dict,
    alpha_schedule: List[float],
    prefetch_levels: int,
    alpha_window_size: float = 0.1,
) -> List[InfiniteLane]:
    """Create one Map-Elites instance+stream per alpha for directional difficulty routing."""
    streams: List[InfiniteLane] = []
    for idx, alpha in enumerate(alpha_schedule):
        stream_request_payload = _build_stream_request_payload(
            base_request_payload,
            alpha=alpha,
            alpha_window_size=alpha_window_size,
        )
        instance_id = api_client.create_instance(alphas=_alpha_window(alpha, alpha_window_size))
        stream = LevelStreamBuffer(
            api_client=api_client,
            instance_id=instance_id,
            agent_name=f"{agent_name}|a={alpha}",
            request_payload=stream_request_payload,
            prefetch_levels=prefetch_levels,
            difficulty=f"alpha:{alpha}",
        )
        # Initialize only the starting lane; other alpha lanes generate on first use.
        if idx == 0:
            stream.refill(min_size=prefetch_levels)
        streams.append(
            InfiniteLane(
                alpha=float(alpha),
                instance_id=instance_id,
                stream=stream,
                agent_name_suffix=f"|a={alpha}",
            )
        )
    return streams


def _build_streams_for_provided_instance(
    api_client: WorldGenerationApiClient,
    instance_id: str,
    agent_name: str,
    request_payload: dict,
    alpha_schedule: List[float],
    prefetch_levels: int,
    alpha_window_size: float,
) -> List[InfiniteLane]:
    """
    Build one client stream per alpha using the same existing instance.

    This preserves pipe-based alpha movement even when the caller pins
    generation to a pre-created instance via --instance-id.
    """
    streams: List[InfiniteLane] = []
    for idx, alpha in enumerate(alpha_schedule):
        stream_request_payload = _build_stream_request_payload(
            request_payload,
            alpha=alpha,
            alpha_window_size=alpha_window_size,
        )
        stream = LevelStreamBuffer(
            api_client=api_client,
            instance_id=instance_id,
            agent_name=f"{agent_name}|provided|i={instance_id}|a={alpha}",
            request_payload=stream_request_payload,
            prefetch_levels=prefetch_levels,
            difficulty=f"alpha:{alpha}",
        )
        # Keep startup responsive: only warm the initial stream eagerly.
        if idx == 0:
            stream.refill(min_size=prefetch_levels)
        streams.append(
            InfiniteLane(
                alpha=float(alpha),
                instance_id=instance_id,
                stream=stream,
                agent_name_suffix=f"|provided|i={instance_id}|a={alpha}",
            )
        )
    return streams


def _worldgen_hud_line(
    infinite_mode: bool,
    alpha_streams: Optional[List[InfiniteLane]],
    current_alpha_idx: int,
    alpha_window_size: float,
    levels_completed: int,
    tiles_appended: int,
    level_len: Optional[int],
    pipe_alpha_step: float,
) -> str:
    """Build concise HUD diagnostics for infinite world-generation mode."""
    if not infinite_mode:
        return "WORLD: static map"
    if not alpha_streams:
        return "WORLD: infinite (initializing streams...)"

    idx = max(0, min(len(alpha_streams) - 1, int(current_alpha_idx)))
    current = alpha_streams[idx]
    current_alpha = float(current.alpha)
    low, high = _alpha_window(current_alpha, alpha_window_size)

    stream = current.stream
    queued = stream.size() if stream is not None else 0
    generation = stream.latest_generation() if stream is not None else None
    instance_id = str(current.instance_id)
    instance_short = instance_id[:8] if instance_id else "-"

    len_token = f"LEN:{int(level_len)}" if level_len is not None else "LEN:-"
    generation_token = f"G:{int(generation)}" if generation is not None else "G:-"
    return (
        f"WG:INF A:{current_alpha:0.2f} W:[{low:0.2f},{high:0.2f}] "
        f"S:{idx + 1}/{len(alpha_streams)} dA:{pipe_alpha_step:0.2f} Q:{queued:02d} {generation_token} I:{instance_short} "
        f"APP:{levels_completed} +T:{tiles_appended} {len_token}"
    )


def _human_record_path(filename: str, ranking_file: Optional[str] = None) -> str:
    """Human metrics and replays live next to the ranking (history/ by default)."""
    return str(Path(ranking_file or _default_time_trial_ranking_path()).with_name(filename))


def _default_time_trial_ranking_path() -> str:
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(base, "history", "human_time_trial_ranking.json")


def _format_clock(seconds: float) -> str:
    clamped = max(0.0, float(seconds))
    minutes = int(clamped // 60)
    secs = clamped - minutes * 60
    return f"{minutes:02d}:{secs:04.1f}"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_time_trial_ranking(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {"updated_at": _iso_now(), "entries": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {"updated_at": _iso_now(), "entries": []}

    entries = raw.get("entries", []) if isinstance(raw, dict) else []
    if not isinstance(entries, list):
        entries = []
    return {
        "updated_at": str(raw.get("updated_at", _iso_now())) if isinstance(raw, dict) else _iso_now(),
        "entries": entries,
    }


def _ranking_board(entry: Dict[str, Any]) -> str:
    """Runs are only comparable with others on the same levels, so each selection is a board."""
    mode = entry.get("mode")
    if mode is None:
        # Entries saved before the mode was recorded: fixed maps always started at 300 s.
        mode = "map" if float(entry.get("initial_time_seconds", 0.0) or 0.0) == 300.0 else "infinite"
    if mode == "infinite":
        return "infinite"
    return f"{mode}:{','.join(entry.get('levels') or ['unrecorded'])}"


def _board_entries(entries: List[Dict[str, Any]], board: str) -> List[Dict[str, Any]]:
    return [entry for entry in entries if _ranking_board(entry) == board]


def _sorted_ranking_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order the entries of one board, best first."""
    def _score_key(entry: Dict[str, Any]) -> tuple[float, float, float, str]:
        survived = float(entry.get("survived_seconds", 0.0) or 0.0)
        player = str(entry.get("player", ""))
        if entry.get("mode") == "levels":
            # Levels have an end: more cleared, then further into the next one, then faster.
            return (
                float(entry.get("levels_cleared", 0) or 0),
                float(entry.get("progress_px", 0.0) or 0.0),
                -survived,
                player,
            )
        bonus = float(entry.get("bonus_time_seconds", 0.0) or 0.0)
        remaining = float(entry.get("remaining_seconds", 0.0) or 0.0)
        return (survived, bonus, remaining, player)

    return sorted(entries, key=_score_key, reverse=True)


def _ranking_line(position: int, entry: Dict[str, Any]) -> str:
    line = f"#{position} {entry.get('player', 'unknown')} "
    if entry.get("mode") == "levels":
        line += f"{int(entry.get('levels_cleared', 0) or 0)}/{len(entry.get('levels') or [])} levels "
    return line + f"{float(entry.get('survived_seconds', 0.0) or 0.0):.1f}s"


def _ranking_lines(entries: List[Dict[str, Any]]) -> List[str]:
    ordered = _sorted_ranking_entries(entries)[:5]
    return [_ranking_line(i, row) for i, row in enumerate(ordered, start=1)] or ["No runs logged yet"]


def _rank_position(entries: List[Dict[str, Any]], player_name: str) -> int:
    key = str(player_name or "").strip()
    ordered = _sorted_ranking_entries(entries)
    if not key:
        return len(ordered) + 1
    for idx, row in enumerate(ordered, start=1):
        if str(row.get("player", "")).strip() == key:
            return idx
    return len(ordered) + 1


def _format_rank_change_message(previous_rank: Optional[int], new_rank: int, total: int) -> str:
    if total <= 0:
        return "Rank: #1/1"
    if previous_rank is None or previous_rank <= 0 or previous_rank == new_rank:
        return f"Rank: #{new_rank}/{total}"
    if new_rank < previous_rank:
        return f"Rank improved to #{new_rank}/{total}"
    return f"Rank dropped to #{new_rank}/{total}"


def _save_time_trial_ranking(path: str, entries: List[Dict[str, Any]]) -> None:
    if not path:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    boards = dict.fromkeys(_ranking_board(entry) for entry in entries)
    payload = {
        "updated_at": _iso_now(),
        "entries": [
            entry
            for board in boards
            for entry in _sorted_ranking_entries(_board_entries(entries, board))
        ],
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass
    os.replace(tmp_path, path)


_CONTROLS = [
    ("LEFT RIGHT / A D", "move"), ("Z / SPACE", "jump"), ("X / SHIFT", "run"),
    ("DOWN / S", "crouch, pipe"), ("F3", "debug"),
]


def _configure_hud(env: Any, infinite_mode: bool) -> None:
    """Players get a clean HUD; F3 brings the debug data back."""
    renderer = getattr(env, "_renderer", None)
    if renderer is not None:
        renderer.show_debug = False
        renderer.show_progress = not infinite_mode


def _toggle_debug(env: Any) -> None:
    renderer = getattr(env, "_renderer", None)
    if renderer is not None:
        renderer.show_debug = not renderer.show_debug


def _draw_between_tries_ui(
    env: Any,
    title: str,
    summary_lines: List[str],
    ranking_lines: List[str],
    fps: int,
    clock_seconds: Optional[float] = None,
    ranking_title: str = "Ranking",
    highlight_rank: Optional[int] = None,
    editable_label: str = "",
    editable_text: str = "",
    primary_label: str = "PLAY",
    secondary_label: str = "RESTART",
    show_controls: bool = False,
) -> Dict[str, Any]:
    """Draw a menu over the frozen game. Returns the clickable area of each action."""
    try:
        import pygame
    except ImportError:
        return {}

    renderer = getattr(env, "_renderer", None)
    screen = getattr(renderer, "_screen", None)
    if screen is None or not pygame.get_init():
        return {}
    import ui

    # Everything is redrawn, or the dimming would add up frame after frame.
    renderer.draw(env._gs)
    renderer.compose(overlay=False)
    width, height = screen.get_size()
    dim = pygame.Surface((width, height))
    dim.set_alpha(150)
    screen.blit(dim, (0, 0))

    pad = 28
    wanted_h = 420 + (90 if editable_label else 0) + (40 if show_controls else 0)
    panel = pygame.Rect(0, 0, min(width - 24, 900), min(height - 24, wanted_h))
    # Over the game, without covering the HUD if there is room.
    game_h = height - renderer._hud_height
    panel.center = (width // 2, (game_h if panel.h + 24 <= game_h else height) // 2)
    ui.box(screen, panel, ui.BG, ui.LINE, radius=16)
    inner = panel.inflate(-2 * pad, -2 * pad)

    clock_w = 0
    if clock_seconds is not None:
        clock_w = ui.text(
            screen, _format_clock(clock_seconds), inner.topright, 30,
            ui.RED if clock_seconds <= _LOW_TIME_SECONDS else ui.ACCENT, True, "topright",
        ).w + 20
    ui.text(screen, title, inner.topleft, 34, bold=True, width=inner.w - clock_w)
    y = inner.y + 56

    if editable_label:
        ui.text(screen, editable_label, (inner.x, y), 14, ui.MUTED)
        field = pygame.Rect(inner.x, y + 22, inner.w, 42)
        ui.box(screen, field, ui.FIELD, ui.BLUE, radius=8)
        written = ui.text(screen, editable_text, (field.x + 14, field.centery), 21, ui.TEXT, True,
                          "midleft", field.w - 36)
        if pygame.time.get_ticks() % 1000 < 600:
            caret_x = field.x + 16 + (written.w if editable_text else 0)
            pygame.draw.line(screen, ui.ACCENT, (caret_x, field.y + 9), (caret_x, field.bottom - 10), 2)
        y = field.bottom + 24

    buttons_y = inner.bottom - 46
    body_bottom = buttons_y - 16
    if show_controls:
        body_bottom -= 36
        ui.key_hints(screen, _CONTROLS, (inner.x, body_bottom + 6), inner.w)

    column_w = (inner.w - 36) // 2 if ranking_lines else inner.w
    ui.facts(screen, summary_lines, pygame.Rect(inner.x, y, column_w, body_bottom - y))
    if ranking_lines:
        x = inner.right - column_w
        ui.text(screen, ranking_title.upper(), (x, y), 15, ui.BLUE, True)
        for i, line in enumerate(ranking_lines, start=1):
            entry = pygame.Rect(x, y + 26 + (i - 1) * 32, column_w, 28)
            if entry.bottom > body_bottom:
                break
            mine = i == highlight_rank
            ui.box(screen, entry, ui.FOCUS if mine else ui.PANEL, None, radius=6)
            ui.text(screen, line, (entry.x + 10, entry.centery), 16,
                    ui.ACCENT if mine else ui.TEXT, mine, "midleft", column_w - 20)

    button_w = min(230, (inner.w - 28) // 3)
    buttons = {
        "quit": pygame.Rect(inner.x, buttons_y, min(130, button_w), 46),
        "continue": pygame.Rect(inner.right - button_w, buttons_y, button_w, 46),
    }
    mouse = pygame.mouse.get_pos()
    ui.button(screen, buttons["quit"], "QUIT", "ESC", hover=buttons["quit"].collidepoint(mouse))
    ui.button(screen, buttons["continue"], primary_label, "ENTER", True,
              buttons["continue"].collidepoint(mouse))
    if secondary_label:
        rect = buttons["restart"] = pygame.Rect(
            buttons["continue"].x - 14 - min(170, button_w), buttons_y, min(170, button_w), 46)
        # While a name is being written, R is just a letter.
        ui.button(screen, rect, secondary_label, "" if editable_label else "R",
                  hover=rect.collidepoint(mouse))

    pygame.display.flip()
    if getattr(renderer, "_clock", None):
        renderer._clock.tick(fps)
    return buttons


def _intermission_wait(
    env: Any,
    title: str,
    summary_lines: List[str],
    ranking_lines: List[str],
    timer_deadline: float,
    fps: int,
    clock_deadline: Optional[float] = None,
    editable_label: str = "",
    initial_text: str = "",
    max_text_length: int = 24,
    **look: Any,
) -> HoldHudResult:
    """
    Show a menu until the player chooses or ``timer_deadline`` passes. ``clock_deadline``
    is the end of the run when its clock keeps running meanwhile; ``look`` goes to
    ``_draw_between_tries_ui`` as it is.
    """
    try:
        import pygame
    except ImportError:
        return HoldHudResult(action="continue", text=initial_text)
    if not pygame.get_init():
        return HoldHudResult(action="continue", text=initial_text)

    max_text_length = max(1, int(max_text_length))
    current_text = str(initial_text or "")[:max_text_length]
    buttons: Dict[str, Any] = {}

    while True:
        if time.monotonic() >= timer_deadline:
            return HoldHudResult(action="timeout", text=current_text)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return HoldHudResult(action="quit", text=current_text)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for action, rect in buttons.items():
                    if rect.collidepoint(event.pos):
                        return HoldHudResult(action=action, text=current_text)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return HoldHudResult(action="quit", text=current_text)
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return HoldHudResult(action="continue", text=current_text)
            if editable_label:
                typed = str(getattr(event, "unicode", "") or "")
                if event.key == pygame.K_BACKSPACE:
                    current_text = current_text[:-1]
                elif typed.isprintable():
                    current_text = (current_text + typed)[:max_text_length]
            elif event.key == pygame.K_q:
                return HoldHudResult(action="quit", text=current_text)
            elif event.key == pygame.K_SPACE:
                return HoldHudResult(action="continue", text=current_text)
            elif event.key == pygame.K_r:
                return HoldHudResult(action="restart", text=current_text)

        buttons = _draw_between_tries_ui(
            env=env,
            title=title,
            summary_lines=summary_lines,
            ranking_lines=ranking_lines,
            fps=fps,
            clock_seconds=(
                None if clock_deadline is None else max(0.0, clock_deadline - time.monotonic())
            ),
            editable_label=editable_label,
            editable_text=current_text,
            **look,
        )


def _rename_lane_agent_names(alpha_streams: Optional[List[InfiniteLane]], player_name: str) -> None:
    if not alpha_streams:
        return
    base_name = str(player_name or "human_player").strip() or "human_player"
    for lane in alpha_streams:
        lane.stream.agent_name = f"{base_name}{lane.agent_name_suffix}"


def _run_in_daemon_thread(task: Callable[[], Any], name: str) -> Future:
    """Run a task in the background without keeping the program alive for it."""
    future: Future = Future()

    def work() -> None:
        try:
            future.set_result(task())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=work, name=name, daemon=True).start()
    return future


def _pull_next_chunk(
    stream: LevelStreamBuffer,
    rare_pipe_replace_rate: float,
    rare_pipe_blue_share: float,
    rare_pipe_rng: random.Random,
    refill_target: int,
    rare_pipe_state: Optional[Dict[str, Any]] = None,
    rare_pipe_guarantee_window: int = 6,
) -> "pd.DataFrame":
    """Pop next chunk and apply rare-pipe conversion; keeps queue warm."""
    if stream.size() <= 1:
        stream.refill(min_size=max(2, refill_target))
    next_chunk = stream.pop_next()
    chunk = _inject_rare_pipes(
        next_chunk,
        replace_rate=rare_pipe_replace_rate,
        blue_share=rare_pipe_blue_share,
        rng=rare_pipe_rng,
    )
    if rare_pipe_state is not None:
        chunk = _enforce_rare_pipe_guarantee(
            chunk,
            state=rare_pipe_state,
            guarantee_window=rare_pipe_guarantee_window,
            rng=rare_pipe_rng,
        )
    return chunk


def _build_game_state_for_chunk(level_chunk: "pd.DataFrame") -> Any:
    # The same modules as ``env``: the package ones would be a second copy of the
    # classes, whose states the renderer does not recognise.
    from game_state import GameState
    from tilemap import parse_tilemap

    return GameState(tilemap_source=parse_tilemap(level_chunk).clone())


def _prime_lane_state(
    lane: InfiniteLane,
    rare_pipe_replace_rate: float,
    rare_pipe_blue_share: float,
    rare_pipe_rng: random.Random,
    rare_pipe_state: Optional[Dict[str, Any]],
    rare_pipe_guarantee_window: int,
) -> None:
    if lane.game_state is not None:
        return
    lane.game_state = _build_game_state_for_chunk(
        _pull_next_chunk(
            lane.stream,
            rare_pipe_replace_rate=rare_pipe_replace_rate,
            rare_pipe_blue_share=rare_pipe_blue_share,
            rare_pipe_rng=rare_pipe_rng,
            refill_target=max(2, lane.stream.prefetch_levels),
            rare_pipe_state=rare_pipe_state,
            rare_pipe_guarantee_window=rare_pipe_guarantee_window,
        )
    )


def _save_env_to_lane(env: Any, lane: InfiniteLane) -> None:
    lane.game_state = copy.deepcopy(env._gs)


def _load_lane_into_env(env: Any, lane: InfiniteLane) -> int:
    if lane.game_state is None:
        raise RuntimeError(f"Lane alpha={lane.alpha:.2f} is not initialized")
    env._gs = copy.deepcopy(lane.game_state)
    env._tilemap_source = env._gs.tilemap_source.clone()
    return int(env._gs.tilemap.width)


def _try_prime_lane(lane: InfiniteLane, **rare_pipe_options: Any) -> bool:
    """Prepare the first world of a lane if one has arrived; never waits for it."""
    if lane.game_state is None and lane.stream.has_ready():
        try:
            _prime_lane_state(lane, **rare_pipe_options)
        except RuntimeError as e:
            print(f"  World for alpha={lane.alpha:.2f} not usable yet: {e}")
    return lane.game_state is not None


def _prime_preview_lanes(
    alpha_streams: Optional[List[InfiniteLane]],
    current_idx: int,
    **rare_pipe_options: Any,
) -> None:
    """Prepare the worlds behind the pipes, at most one per call. Cheap every frame."""
    if not alpha_streams:
        return
    for idx in (current_idx + 1, current_idx - 1):
        if (
            0 <= idx < len(alpha_streams)
            and alpha_streams[idx].game_state is None
            and _try_prime_lane(alpha_streams[idx], **rare_pipe_options)
        ):
            return


def _append_is_due(
    alpha_streams: Optional[List[InfiniteLane]],
    current_idx: int,
    remaining_tiles: int,
    append_trigger_tiles: int,
) -> bool:
    """Append ahead of time, but only wait for a chunk when the map is about to end."""
    if remaining_tiles > max(_MIN_APPEND_TRIGGER_TILES, append_trigger_tiles):
        return False
    if not alpha_streams or remaining_tiles <= _LAST_TILES_TO_APPEND:
        return True
    return alpha_streams[current_idx].stream.has_ready()


def _schedule_alpha_refills(
    alpha_streams: List[InfiniteLane],
    current_idx: int,
    prefetch_levels: int,
) -> None:
    """Proactively top-up current and neighboring difficulty streams before depletion."""
    if not alpha_streams:
        return
    watch = {current_idx, max(0, current_idx - 1), min(len(alpha_streams) - 1, current_idx + 1)}
    for idx in watch:
        stream = alpha_streams[idx].stream
        if hasattr(stream, "refill") and stream.size() < max(2, prefetch_levels // 2):
            stream.refill(min_size=prefetch_levels)


def _append_level_to_env(env: Any, level_chunk: "pd.DataFrame") -> int:
    """Append a tile chunk and instantiate its contextual enemies and cannons."""
    import numpy as np

    from tilemap import parse_tilemap, TileType, EnemySpawn
    from entities import (
        Goomba, GreenKoopa, RedKoopa, FlyingKoopa, PiranhaPlant, CannonHead,
    )
    from constants import TILE_SIZE, GOOMBA_W, KOOPA_W

    gs = env._gs
    gs.smooth_camera = True  # a late chunk must not make the view jump
    chunk_tm = parse_tilemap(level_chunk)
    current_tm = gs.tilemap
    source_tm = gs.tilemap_source
    col_offset = current_tm.width

    target_h = max(current_tm.height, chunk_tm.height)

    def _pad_rows(tiles: np.ndarray, height: int) -> np.ndarray:
        if tiles.shape[0] >= height:
            return tiles
        pad = np.zeros((height - tiles.shape[0], tiles.shape[1]), dtype=tiles.dtype)
        return np.vstack([tiles, pad])

    left_tiles = _pad_rows(current_tm.tiles, target_h)
    right_tiles = _pad_rows(chunk_tm.tiles, target_h)
    combined_tiles = np.hstack([left_tiles, right_tiles]).astype(np.int8, copy=False)
    combined_spawns = list(current_tm.enemy_spawns) + [
        (col + col_offset, row) for (col, row) in chunk_tm.enemy_spawns
    ]
    existing_entities = current_tm.enemy_entities
    if existing_entities is None:
        existing_entities = [
            EnemySpawn(col, row, 'goomba')
            for col, row in current_tm.enemy_spawns
        ]
    combined_enemy_entities = list(existing_entities) + [
        EnemySpawn(spawn.col + col_offset, spawn.row, spawn.kind)
        for spawn in chunk_tm.enemy_entities
    ]

    for tm in (current_tm, source_tm):
        tm.tiles = combined_tiles.copy() if tm is source_tm else combined_tiles
        tm.enemy_spawns = list(combined_spawns)
        tm.enemy_entities = list(combined_enemy_entities)
        tm.width = combined_tiles.shape[1]
        tm.height = combined_tiles.shape[0]

    for spawn in chunk_tm.enemy_entities:
        col = spawn.col + col_offset
        x = col * TILE_SIZE
        y = spawn.row * TILE_SIZE
        if spawn.kind == 'goomba':
            gs.goombas.append(Goomba(
                x=float(x + (TILE_SIZE - GOOMBA_W) // 2),
                y=float(y),
                vx=0.0,
            ))
        elif spawn.kind in ('green_koopa', 'red_koopa', 'flying_koopa'):
            koopa_x = x + (TILE_SIZE - KOOPA_W) / 2
            if spawn.kind == 'green_koopa':
                gs.koopas.append(GreenKoopa(x=float(koopa_x), y=float(y)))
            elif spawn.kind == 'red_koopa':
                gs.koopas.append(RedKoopa(x=float(koopa_x), y=float(y)))
            else:
                gs.koopas.append(FlyingKoopa(
                    x=float(koopa_x), y=float(y), origin_y=float(y)
                ))
        elif spawn.kind == 'piranha':
            gs.piranha_plants.append(PiranhaPlant.from_spawn(col, spawn.row))

    for row in range(chunk_tm.height):
        for col in range(chunk_tm.width):
            if chunk_tm.get(col, row) == TileType.CANNON_HEAD:
                gs.cannons.append(CannonHead(col + col_offset, row))

    return chunk_tm.width


def _cell_grid(chunk: "pd.DataFrame") -> List[List[str]]:
    """Read a chunk at once: scanning it cell by cell in pandas drops frames."""
    return [[str(value).strip() for value in row] for row in chunk.values.tolist()]


def _inject_rare_pipes(
    level_chunk: "pd.DataFrame",
    replace_rate: float,
    blue_share: float,
    rng: random.Random,
) -> "pd.DataFrame":
    """
    Replace a subset of regular upward pipes with rare red/blue pipe symbols.

    Input pipe symbols:
      top:  < >
      body: [ ]

    Output symbols:
      red:  r R / u U
      blue: v V / w W
    """
    if replace_rate <= 0:
        return level_chunk

    try:
        import pandas as pd
    except ImportError:
        return level_chunk

    if not isinstance(level_chunk, pd.DataFrame):
        chunk = pd.DataFrame(level_chunk)
    else:
        chunk = level_chunk.copy(deep=True)

    h, w = chunk.shape
    if h < 2 or w < 2:
        return chunk

    def _cell(r: int, c: int) -> str:
        return str(chunk.iat[r, c]).strip()

    cells = _cell_grid(chunk)
    candidates = []
    for row in range(h - 1):
        for col in range(w - 1):
            if cells[row][col] != "<" or cells[row][col + 1] != ">":
                continue
            # Only consider complete upward-pipe tops with body beneath.
            if cells[row + 1][col] != "[" or cells[row + 1][col + 1] != "]":
                continue
            candidates.append((row, col))

    for row, col in candidates:
        if rng.random() > replace_rate:
            continue

        if rng.random() < blue_share:
            top_l, top_r = "v", "V"
            body_l, body_r = "w", "W"
        else:
            top_l, top_r = "r", "R"
            body_l, body_r = "u", "U"

        chunk.iat[row, col] = top_l
        chunk.iat[row, col + 1] = top_r

        body_row = row + 1
        while body_row < h and _cell(body_row, col) == "[" and _cell(body_row, col + 1) == "]":
            chunk.iat[body_row, col] = body_l
            chunk.iat[body_row, col + 1] = body_r
            body_row += 1

    return chunk


def _pipe_candidates(
    chunk: "pd.DataFrame",
    top_left: str,
    top_right: str,
    body_left: str,
    body_right: str,
) -> List[tuple[int, int]]:
    """Return (row, col) candidates for pipe tops with matching body below."""
    h, w = chunk.shape

    cells = _cell_grid(chunk)
    out: List[tuple[int, int]] = []
    for row in range(h - 1):
        for col in range(w - 1):
            if cells[row][col] != top_left or cells[row][col + 1] != top_right:
                continue
            if cells[row + 1][col] != body_left or cells[row + 1][col + 1] != body_right:
                continue
            out.append((row, col))
    return out


def _spawn_synthetic_rare_pipe(
    chunk: "pd.DataFrame",
    color: str,
    rng: random.Random,
) -> bool:
    """
    Create a minimal 2-tile-tall rare pipe on top of existing solid support.

    Returns True if a synthetic pipe was placed.
    """
    h, w = chunk.shape
    if h < 3 or w < 2:
        return False

    support_tiles = {
        "X", "S", "B", "b", "Q", "?",
        "<", ">", "[", "]",
        "r", "R", "u", "U",
        "v", "V", "w", "W",
    }
    replaceable = {"-", "o", "E"}

    cells = _cell_grid(chunk)
    candidates: List[tuple[int, int]] = []
    # support_row is the row under the pipe body.
    for support_row in range(2, h):
        top_row = support_row - 2
        body_row = support_row - 1
        for col in range(w - 1):
            if cells[support_row][col] not in support_tiles or cells[support_row][col + 1] not in support_tiles:
                continue
            if cells[top_row][col] not in replaceable or cells[top_row][col + 1] not in replaceable:
                continue
            if cells[body_row][col] not in replaceable or cells[body_row][col + 1] not in replaceable:
                continue
            candidates.append((top_row, col))

    if not candidates:
        return False

    row, col = candidates[rng.randrange(len(candidates))]
    if color == "red":
        top_l, top_r, body_l, body_r = "r", "R", "u", "U"
    else:
        top_l, top_r, body_l, body_r = "v", "V", "w", "W"

    chunk.iat[row, col] = top_l
    chunk.iat[row, col + 1] = top_r
    chunk.iat[row + 1, col] = body_l
    chunk.iat[row + 1, col + 1] = body_r
    return True


def _recolor_pipe_at(
    chunk: "pd.DataFrame",
    row: int,
    col: int,
    src_body_left: str,
    src_body_right: str,
    dst_top_left: str,
    dst_top_right: str,
    dst_body_left: str,
    dst_body_right: str,
) -> None:
    """Recolor one full vertical pipe (top + contiguous body)."""
    h, _ = chunk.shape

    def _cell(r: int, c: int) -> str:
        return str(chunk.iat[r, c]).strip()

    chunk.iat[row, col] = dst_top_left
    chunk.iat[row, col + 1] = dst_top_right

    body_row = row + 1
    while body_row < h and _cell(body_row, col) == src_body_left and _cell(body_row, col + 1) == src_body_right:
        chunk.iat[body_row, col] = dst_body_left
        chunk.iat[body_row, col + 1] = dst_body_right
        body_row += 1


def _rare_pipe_presence(chunk: "pd.DataFrame") -> Dict[str, bool]:
    """Check whether chunk currently contains red/blue rare pipe tops."""
    values = set(str(v).strip() for v in chunk.values.ravel().tolist())
    return {
        "red": ("r" in values and "R" in values),
        "blue": ("v" in values and "V" in values),
    }


def _enforce_rare_pipe_guarantee(
    chunk: "pd.DataFrame",
    state: Dict[str, Any],
    guarantee_window: int,
    rng: random.Random,
) -> "pd.DataFrame":
    """
    Ensure both rare pipe colors appear eventually.

    Conditions:
    1) Bootstrap: until each color is seen at least once, force missing colors.
    2) Max-gap: if a color has been absent for `guarantee_window` chunks, force it.
    """
    present = _rare_pipe_presence(chunk)
    seen = state.setdefault("seen", {"red": False, "blue": False})
    miss = state.setdefault("miss", {"red": 0, "blue": 0})

    forced_colors: List[str] = []
    for color in ("red", "blue"):
        if not seen.get(color, False):
            forced_colors.append(color)
        elif miss.get(color, 0) >= max(1, guarantee_window):
            forced_colors.append(color)

    for color in forced_colors:
        if present.get(color, False):
            continue

        regular = _pipe_candidates(chunk, "<", ">", "[", "]")
        if regular:
            row, col = regular[rng.randrange(len(regular))]
            if color == "red":
                _recolor_pipe_at(chunk, row, col, "[", "]", "r", "R", "u", "U")
            else:
                _recolor_pipe_at(chunk, row, col, "[", "]", "v", "V", "w", "W")
            present = _rare_pipe_presence(chunk)
            continue

        # Fallback: recolor opposite rare pipe if available.
        if color == "red":
            opp = _pipe_candidates(chunk, "v", "V", "w", "W")
            if opp:
                row, col = opp[rng.randrange(len(opp))]
                _recolor_pipe_at(chunk, row, col, "w", "W", "r", "R", "u", "U")
                present = _rare_pipe_presence(chunk)
        else:
            opp = _pipe_candidates(chunk, "r", "R", "u", "U")
            if opp:
                row, col = opp[rng.randrange(len(opp))]
                _recolor_pipe_at(chunk, row, col, "u", "U", "v", "V", "w", "W")
                present = _rare_pipe_presence(chunk)

        # Last-resort fallback: synthesize a rare pipe even when no natural
        # pipes are present in this chunk.
        if not present.get(color, False):
            placed = _spawn_synthetic_rare_pipe(chunk, color=color, rng=rng)
            if placed:
                present = _rare_pipe_presence(chunk)

    for color in ("red", "blue"):
        if present.get(color, False):
            seen[color] = True
            miss[color] = 0
        else:
            miss[color] = int(miss.get(color, 0)) + 1

    return chunk


def _replace_level_in_env(env: Any, level_chunk: "pd.DataFrame") -> int:
    """Replace active world with a new level while preserving Mario counters."""
    try:
        from .tilemap import parse_tilemap
    except ImportError:
        from tilemap import parse_tilemap

    gs = env._gs
    next_tm = parse_tilemap(level_chunk)
    mario_stats = {
        "coins": gs.mario.coins,
        "score": gs.mario.score,
        "kills": gs.mario.kills,
        "state": gs.mario.state,
    }

    gs.tilemap_source = next_tm.clone()
    gs.tilemap = gs.tilemap_source.clone()
    gs.mario = gs._spawn_mario()
    gs.mario.coins = mario_stats["coins"]
    gs.mario.score = mario_stats["score"]
    gs.mario.kills = mario_stats["kills"]
    gs.mario.state = mario_stats["state"]
    gs.goombas = gs._spawn_goombas()

    # Keep episode continuity but reset local progression against new map origin.
    gs.done = False
    gs._max_x = gs.mario.x
    gs._prev_x = gs.mario.x
    return gs.tilemap.width


def _transport_via_pipe(
    env: Any,
    alpha_streams: Optional[List[InfiniteLane]],
    current_alpha_idx: int,
    pipe_color: str,
    fps: int,
    rare_pipe_replace_rate: float,
    rare_pipe_blue_share: float,
    rare_pipe_rng: random.Random,
    rare_pipe_state: Dict[str, Any],
    rare_pipe_guarantee_window: int,
) -> tuple[bool, int]:
    """
    Travel through a rare red/blue pipe to the neighbouring difficulty.

    Not transported means that Mario came back out of the same pipe, because the
    player did not want to wait for a world still being generated.
    """
    if not alpha_streams:
        print(f"  → {pipe_color.title()} pipe has no stream target in standard mode")
        return False, current_alpha_idx

    from pipe_transition import PipeTransition, carry_mario, stand_on_floor

    harder = pipe_color == "blue"
    if harder:
        target_idx = min(len(alpha_streams) - 1, current_alpha_idx + 1)
    else:
        target_idx = max(0, current_alpha_idx - 1)

    current_lane = alpha_streams[current_alpha_idx]
    target_lane = alpha_streams[target_idx]
    if target_lane is current_lane:
        title = "ALREADY THE HARDEST WORLD" if harder else "ALREADY THE EASIEST WORLD"
    else:
        title = "HARDER WORLD" if harder else "EASIER WORLD"

    def world_ready() -> bool:
        if target_lane is current_lane or target_lane.game_state is not None:
            return True
        target_lane.stream.refill()
        return _try_prime_lane(
            target_lane,
            rare_pipe_replace_rate=rare_pipe_replace_rate,
            rare_pipe_blue_share=rare_pipe_blue_share,
            rare_pipe_rng=rare_pipe_rng,
            rare_pipe_state=rare_pipe_state,
            rare_pipe_guarantee_window=rare_pipe_guarantee_window,
        )

    with PipeTransition(env, fps) as transition:
        transition.enter()
        if not transition.wait(world_ready, [title, f"ALPHAx10  {target_lane.alpha * 10.0:0.1f}"]):
            transition.leave(from_pipe=True)
            return False, current_alpha_idx

        _save_env_to_lane(env, current_lane)
        rider = env._gs.mario
        new_w = _load_lane_into_env(env, target_lane)
        # A world left through a pipe was saved with Mario standing on that pipe.
        from_pipe = env._gs.mario.pipe_entry_latched
        if not from_pipe:
            stand_on_floor(env._gs.mario)
        carry_mario(rider, env)
        env._gs.mario.on_ground = True
        # Down is probably still held: only a new press may enter a pipe here.
        env._gs.mario.previous_down = env._gs.mario.pipe_entry_latched = True
        transition.leave(from_pipe=from_pipe)

    print(
        f"  → Entered {pipe_color} pipe: alpha {current_lane.alpha:.2f} → {target_lane.alpha:.2f} "
        f"(width={new_w})"
    )
    return True, target_idx


def run(
    map_path: Optional[Union[str, "pd.DataFrame"]] = None,
    fps: int = FPS,
    infinite_mode: bool = False,
    api_base_url: Optional[str] = None,
    instance_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    agent_hash: Optional[str] = None,
    case_id: Optional[str] = None,
    pool_request_payload: Optional[dict] = None,
    alpha_schedule: Optional[List[float]] = None,
    alpha_full_interval: bool = True,
    pipe_alpha_step: float = 0.05,
    alpha_window_size: float = 0.1,
    prefetch_levels: int = 3,
    append_trigger_tiles: int = 30,
    rare_pipe_replace_rate: float = 0.18,
    rare_pipe_blue_share: float = 0.05,
    rare_pipe_seed: Optional[int] = None,
    rare_pipe_guarantee_window: int = 6,
    schema_store_path: Optional[str] = None,
    save_trajectories: bool = False,
    levels: Optional[List[DomainLevel]] = None,
) -> None:
    try:
        import pygame
    except ImportError:
        print("pygame is required.  Install with: pip install pygame")
        sys.exit(1)

    from background_music import GAMEPLAY, play_music
    from env import MarioEnv
    from metrics import MetricsTracker
    from constants import TILE_SIZE

    resolved_agent_name = str(agent_name or agent_hash or "human_player").strip() or "human_player"
    run_id = f"human-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    if save_trajectories and not schema_store_path:
        schema_store_path = "checkpoints/experiments.sqlite3"
    experiment_store = None
    schema_snapshot = None
    registry = _get_registry()
    registry.record_run_start(
        agent_name=resolved_agent_name,
        mode="human_play",
        run_id=run_id,
        case_id=case_id,
        metadata={"infinite_mode": infinite_mode, "objective": "freeplay"},
    )

    api_client: Optional[WorldGenerationApiClient] = None
    alpha_streams: Optional[List[InfiniteLane]] = None
    current_alpha_idx: int = 0
    rare_pipe_rng = random.Random(rare_pipe_seed)
    rare_pipe_state: Dict[str, Any] = {
        "seen": {"red": False, "blue": False},
        "miss": {"red": 0, "blue": 0},
    }

    level_idx = 0
    if levels:
        map_path = levels[0].path
    if not infinite_mode and map_path is None:
        raise ValueError("map_path is required when not in infinite mode")
    env = MarioEnv(
        map_path=(map_path if map_path is not None else _default_preview_map_path()),
        obs_mode="rgb",
        render_mode="human",
        fps=fps,
    )
    _configure_hud(env, infinite_mode)
    if levels:
        env.level_id = levels[0].level_id

    # Validate infinite mode requirements
    if infinite_mode:
        normalized_alphas = (
            _full_interval_alpha_schedule(pipe_alpha_step)
            if alpha_full_interval
            else _normalize_alpha_schedule(alpha_schedule)
        )
        if not api_base_url:
            api_base_url = "http://127.0.0.1:8000"
        if not pool_request_payload:
            pool_request_payload = {
                "example_code": ['1-1','1-2','1-3','2-1','3-1','3-3','4-1','4-2','5-1','5-3','6-1','6-2','6-3','7-1','8-1'],
                "Level_Len": 40,
                "module": 40,
                "batch_size": 1,
                "epochs": 10,
                "use_grammar_degree_grid": True,
                "grammar_min_degree": 2,
                "grammar_end_out_degree": 2,
                "grammar_bulk_repeats": 1,
                "grammar_max_attempts": 256,
            }
        pool_request_payload.setdefault("run_id", run_id)
        api_client = WorldGenerationApiClient(api_base_url)

        print("Waiting for world generation API...")
        try:
            api_client.wait_until_ready()
            print("✓ API ready")
        except RuntimeError as e:
            print(f"✗ Failed to reach API: {e}")
            sys.exit(1)

        print("Creating alpha-mapped instances...")

        def bootstrap_alpha_streams() -> None:
            nonlocal alpha_streams
            try:
                if instance_id:
                    alpha_streams = _build_streams_for_provided_instance(
                        api_client=api_client,
                        instance_id=instance_id,
                        agent_name=resolved_agent_name,
                        request_payload=pool_request_payload,
                        alpha_schedule=normalized_alphas,
                        prefetch_levels=prefetch_levels,
                        alpha_window_size=alpha_window_size,
                    )
                else:
                    alpha_streams = _build_alpha_streams(
                        api_client=api_client,
                        agent_name=resolved_agent_name,
                        base_request_payload=pool_request_payload,
                        alpha_schedule=normalized_alphas,
                        prefetch_levels=prefetch_levels,
                        alpha_window_size=alpha_window_size,
                    )
                current_alpha_idx = 0
                _prime_lane_state(
                    alpha_streams[current_alpha_idx],
                    rare_pipe_replace_rate=rare_pipe_replace_rate,
                    rare_pipe_blue_share=rare_pipe_blue_share,
                    rare_pipe_rng=rare_pipe_rng,
                    rare_pipe_state=rare_pipe_state,
                    rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                )
                print(
                    f"✓ Alpha streams ready ({len(alpha_streams)} streams), "
                    f"starting alpha={alpha_streams[current_alpha_idx].alpha:.2f}"
                )
            except RuntimeError as e:
                print(f"✗ Failed to fetch level: {e}")

        threading.Thread(
            target=bootstrap_alpha_streams,
            name="worldgen-human-bootstrap",
            daemon=True,
        ).start()
    else:
        if map_path is None:
            raise ValueError("map_path is required when not in infinite mode")
        current_map = map_path

    if infinite_mode and alpha_streams:
        _load_lane_into_env(env, alpha_streams[current_alpha_idx])
    tracker = MetricsTracker(keep_steps=True)
    trajectory_writer = None
    last_step_info: Dict[str, Any] = {}

    try:
        if schema_store_path:
            from mario_rl_env.schema import (
                ActionSpace, ExperimentRun, ObservationContract, RLPlayerSnapshot,
                SQLiteExperimentStore, TrainingProvenance, TrainingState,
            )

            experiment_store = SQLiteExperimentStore(schema_store_path)
            experiment_store.upsert_run(ExperimentRun(
                run_id=run_id,
                case_id=case_id,
                evaluation_stage="stage_2_cross_origin" if infinite_mode else "exploratory",
                training_env_backend="procedural_custom_simulator",
                python_version=sys.version.split()[0],
                library_versions={},
            ))
            schema_snapshot = RLPlayerSnapshot(
                player_snapshot_id=str(uuid.uuid4()),
                agent_id=f"{resolved_agent_name}:{case_id or 'default'}",
                agent_name=resolved_agent_name,
                agent_family="human",
                is_trainable=False,
                framework_backend="human",
                observation_contract=ObservationContract(obs_mode="rgb"),
                action_space=ActionSpace(),
                training_state=TrainingState(),
                training_provenance=TrainingProvenance(
                    source_environment="procedural_custom_simulator",
                    is_frozen=True,
                ),
            )
            experiment_store.upsert_snapshot(schema_snapshot)
        obs, _ = env.reset()
        if infinite_mode and alpha_streams:
            _schedule_alpha_refills(
                alpha_streams=alpha_streams,
                current_idx=current_alpha_idx,
                prefetch_levels=prefetch_levels,
            )
        try:
            env.set_hud_extra_line(
                _worldgen_hud_line(
                    infinite_mode=infinite_mode,
                    alpha_streams=alpha_streams,
                    current_alpha_idx=current_alpha_idx,
                    alpha_window_size=alpha_window_size,
                    levels_completed=0,
                    tiles_appended=0,
                    level_len=(pool_request_payload or {}).get("Level_Len") if pool_request_payload else None,
                    pipe_alpha_step=pipe_alpha_step,
                )
            )
        except Exception:
            pass
        tracker.new_episode()
        episode = 0
        total_steps = 0
        schema_episode_count = 0
        schema_episode_start_step = 0
        trajectory_writer = None
        performance_id = ""
        trajectory_uri = None
        last_step_info: Dict[str, Any] = {}
        levels_completed = 0
        tiles_appended = 0
        pipe_cooldown = 0

        def _start_trajectory() -> None:
            nonlocal trajectory_writer, performance_id, trajectory_uri, schema_episode_start_step
            performance_id = str(uuid.uuid4())
            trajectory_uri = None
            schema_episode_start_step = total_steps
            if save_trajectories:
                from mario_rl_env.schema import GzipTrajectoryWriter

                trajectory_uri = str(
                    Path("checkpoints/trajectories") / f"{performance_id}.jsonl.gz"
                )
                trajectory_writer = GzipTrajectoryWriter(trajectory_uri)

        def _finish_schema_episode(
            episode_record: Any, step_info: Dict[str, Any], *,
            terminated: bool, truncated: bool, manual_abort: bool = False,
        ) -> None:
            nonlocal trajectory_writer, schema_episode_count
            if trajectory_writer is not None:
                trajectory_writer.close()
                trajectory_writer = None
            if experiment_store is None or schema_snapshot is None:
                return
            from mario_rl_env.schema.integration import record_episode

            progress_tiles = float(episode_record.max_x) / max(1, TILE_SIZE)
            normalized_info = dict(step_info)
            normalized_info.update({
                "total_reward": float(episode_record.total_reward),
                "steps": int(episode_record.steps),
                "coins": int(episode_record.coins),
                "progress_tiles": progress_tiles,
                "progress_max_tiles": progress_tiles,
                "won": bool(episode_record.won),
                "died": bool(terminated and not episode_record.won),
            })
            record_episode(
                experiment_store,
                run_id=run_id,
                agent_name=resolved_agent_name,
                evaluation_stage="stage_2_cross_origin" if infinite_mode else "exploratory",
                mode="inference",
                split_role="test",
                snapshot=schema_snapshot,
                env=env,
                info=normalized_info,
                episode_index=schema_episode_count,
                total_env_steps_start=schema_episode_start_step,
                total_env_steps_end=total_steps,
                episodes_completed_end=schema_episode_count + 1,
                episode_seconds=float(episode_record.duration_sec),
                total_reward=float(episode_record.total_reward),
                steps=int(episode_record.steps),
                terminated=terminated,
                truncated=truncated,
                performance_id=performance_id,
                trajectory_sidecar_uri=trajectory_uri,
                termination_reason="manual_abort" if manual_abort else None,
            )
            schema_episode_count += 1

        def _write_trajectory_step(action: int, reward: float, step_info: Dict[str, Any]) -> None:
            if trajectory_writer is not None:
                trajectory_writer.write({
                    "step": total_steps,
                    "action": int(action),
                    "reward": float(reward),
                    "mario_x": step_info.get("mario_x"),
                    "mario_y": step_info.get("mario_y"),
                    "coins": step_info.get("coins"),
                    "score": step_info.get("score"),
                    "on_ground": step_info.get("on_ground"),
                })

        _start_trajectory()

        print("=" * 50)
        mode_info = " (Infinite Runner)" if infinite_mode else ""
        print(f"  Mario RL – Human Mode{mode_info}")
        print("  Controls: ←/→/A/D  move   ↓/S crouch/pipe   Z/Space  jump")
        print("            X/Shift/Ctrl  run    R  restart   Q  quit")
        print("=" * 50)

        play_music(GAMEPLAY)
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_F3:
                        _toggle_debug(env)
                    elif event.key == pygame.K_r:
                        current_episode = getattr(tracker, "_current", None)
                        if (
                            experiment_store is not None
                            and current_episode is not None
                            and current_episode.steps
                        ):
                            aborted = tracker.end_episode({"episode": {}})
                            _finish_schema_episode(
                                aborted, last_step_info, terminated=False,
                                truncated=False, manual_abort=True,
                            )
                        elif trajectory_writer is not None:
                            trajectory_writer.close()
                            trajectory_writer = None
                        obs, _ = env.reset()
                        tracker.new_episode()
                        episode += 1
                        _start_trajectory()
                        print(f"\n[Episode {episode}] Restarted")

            actions = _keyboard_actions(pygame)
            action_idx = _actions_to_idx(actions)

            obs, reward, done, trunc, info = env.step_with_actions(actions)
            tracker.record(action_idx, reward, info)
            total_steps += 1
            last_step_info = info
            _write_trajectory_step(action_idx, reward, info)

            try:
                env.set_hud_extra_line(
                    _worldgen_hud_line(
                        infinite_mode=infinite_mode,
                        alpha_streams=alpha_streams,
                        current_alpha_idx=current_alpha_idx,
                        alpha_window_size=alpha_window_size,
                        levels_completed=levels_completed,
                        tiles_appended=tiles_appended,
                        level_len=(pool_request_payload or {}).get("Level_Len") if pool_request_payload else None,
                        pipe_alpha_step=pipe_alpha_step,
                    )
                )
            except Exception:
                pass

            if pipe_cooldown > 0:
                pipe_cooldown -= 1

            if pipe_cooldown == 0 and info.get("pipe_entry") in ("red", "blue"):
                try:
                    transported, current_alpha_idx = _transport_via_pipe(
                        env,
                        alpha_streams,
                        current_alpha_idx,
                        info["pipe_entry"],
                        fps=fps,
                        rare_pipe_replace_rate=rare_pipe_replace_rate,
                        rare_pipe_blue_share=rare_pipe_blue_share,
                        rare_pipe_rng=rare_pipe_rng,
                        rare_pipe_state=rare_pipe_state,
                        rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                    )
                    if transported:
                        pipe_cooldown = max(18, fps // 3)
                        obs = env.render() if env.render_mode == "rgb_array" else obs
                except RuntimeError as e:
                    print(f"  ⚠ Pipe transport failed: {e}")

            if infinite_mode:
                if alpha_streams:
                    _schedule_alpha_refills(
                        alpha_streams=alpha_streams,
                        current_idx=current_alpha_idx,
                        prefetch_levels=prefetch_levels,
                    )
                    _prime_preview_lanes(
                        alpha_streams=alpha_streams,
                        current_idx=current_alpha_idx,
                        rare_pipe_replace_rate=rare_pipe_replace_rate,
                        rare_pipe_blue_share=rare_pipe_blue_share,
                        rare_pipe_rng=rare_pipe_rng,
                        rare_pipe_state=rare_pipe_state,
                        rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                    )
                mario = getattr(getattr(env, "_gs", None), "mario", None)
                tilemap = getattr(getattr(env, "_gs", None), "tilemap", None)
                mario_col = int(getattr(mario, "cx", 0) // TILE_SIZE)
                remaining_tiles = (
                    int(getattr(tilemap, "width", 0)) - mario_col
                    if tilemap is not None
                    else append_trigger_tiles + 1
                )
                if _append_is_due(
                    alpha_streams, current_alpha_idx, remaining_tiles, append_trigger_tiles
                ):
                    try:
                        if not alpha_streams:
                            raise RuntimeError("alpha streams not initialized")
                        current_lane = alpha_streams[current_alpha_idx]
                        next_chunk = _pull_next_chunk(
                            current_lane.stream,
                            rare_pipe_replace_rate=rare_pipe_replace_rate,
                            rare_pipe_blue_share=rare_pipe_blue_share,
                            rare_pipe_rng=rare_pipe_rng,
                            refill_target=prefetch_levels,
                            rare_pipe_state=rare_pipe_state,
                            rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                        )
                        added = _append_level_to_env(env, next_chunk)
                        current_lane.chunks_appended += 1
                        current_lane.tiles_appended += added
                        _save_env_to_lane(env, current_lane)
                        tiles_appended += added
                        levels_completed += 1
                        print(
                            f"  → Appended chunk #{levels_completed} "
                            f"(+{added} tiles, alpha={current_lane.alpha:.2f}, "
                            f"total_width={env._gs.tilemap.width})"
                        )
                    except RuntimeError as e:
                        print(f"  ⚠ Failed to append next level chunk: {e}")

            if done or trunc:
                ep_rec = tracker.end_episode(info)
                _finish_schema_episode(
                    ep_rec, info, terminated=bool(done), truncated=bool(trunc),
                )
                status = "WON 🎉" if ep_rec.won else ("TRUNCATED" if trunc else "DIED 💀")
                print(f"\n[Episode {episode}] {status}  "
                      f"reward={ep_rec.total_reward:.1f}  "
                      f"steps={ep_rec.steps}  "
                      f"coins={ep_rec.coins}  "
                      f"max_x={ep_rec.max_x:.0f}")

                if infinite_mode:
                    # Keep the continuous world; only reset on death/truncation.
                    obs, _ = env.reset()
                    pipe_cooldown = 0
                elif levels and ep_rec.won:
                    level_idx = (level_idx + 1) % len(levels)
                    obs, _ = env.reset(map_path=levels[level_idx].path)
                    env.level_id = levels[level_idx].level_id
                    pipe_cooldown = 0
                    print(f"  Next level: {levels[level_idx].name}")
                else:
                    obs, _ = env.reset()
                    pipe_cooldown = 0

                tracker.new_episode()
                episode += 1
                _start_trajectory()
    finally:
        current_episode = getattr(tracker, "_current", None)
        if (
            experiment_store is not None
            and current_episode is not None
            and current_episode.steps
        ):
            aborted = tracker.end_episode({"episode": {}})
            _finish_schema_episode(
                aborted, last_step_info, terminated=False,
                truncated=False, manual_abort=True,
            )
        elif trajectory_writer is not None:
            trajectory_writer.close()
        env.close()
        if experiment_store is not None:
            experiment_store.close()
        if alpha_streams:
            for alpha_stream in alpha_streams:
                alpha_stream.stream.close()

    print(f"\nTotal episodes: {episode}   Total steps: {total_steps}")
    if infinite_mode:
        print(f"Appended chunks: {levels_completed}   Added tiles: {tiles_appended}")
    tracker.print_summary()
    try:
        save = input("Save replay? [y/N] ").strip().lower()
    except (EOFError, OSError):
        save = ""
    if save == "y":
        metrics_file = _human_record_path("metrics_human.csv")
        replay_file = _human_record_path("replay_human_last.json")
        tracker.save_csv(metrics_file)
        tracker.save_replay(replay_file)
        registry.register(
            artifact_kind="metrics_csv",
            artifact_path=metrics_file,
            case_id=case_id,
            run_id=run_id,
            agent_name=resolved_agent_name,
            mode="human_play",
        )
        registry.register(
            artifact_kind="replay",
            artifact_path=replay_file,
            case_id=case_id,
            run_id=run_id,
            agent_name=resolved_agent_name,
            mode="human_play",
        )

    registry.record_run_complete(
        agent_name=resolved_agent_name,
        mode="human_play",
        run_id=run_id,
        case_id=case_id,
        metrics=tracker.summary(),
    )


def run_survival_time_trial(
    map_path: Optional[Union[str, "pd.DataFrame"]] = None,
    fps: int = FPS,
    infinite_mode: bool = True,
    api_base_url: Optional[str] = None,
    instance_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    agent_hash: Optional[str] = None,
    case_id: Optional[str] = None,
    pool_request_payload: Optional[dict] = None,
    alpha_schedule: Optional[List[float]] = None,
    alpha_full_interval: bool = True,
    pipe_alpha_step: float = 0.1,
    alpha_window_size: float = 0.1,
    prefetch_levels: int = 3,
    append_trigger_tiles: int = 30,
    rare_pipe_replace_rate: float = 0.18,
    rare_pipe_blue_share: float = 0.05,
    rare_pipe_seed: Optional[int] = None,
    rare_pipe_guarantee_window: int = 6,
    initial_time_seconds: float = 90.0,
    lives_total: int = 5,
    bonus_time_coin_seconds: float = 5.0,
    bonus_time_kill_seconds: float = 8.0,
    bonus_time_blue_pipe_seconds: float = 20,
    ranking_path: Optional[str] = None,
    levels: Optional[List[DomainLevel]] = None,
) -> None:
    call_args = dict(locals())  # reused as they are by "play again" and "restart"
    try:
        import pygame
    except ImportError:
        print("pygame is required.  Install with: pip install pygame")
        sys.exit(1)

    from background_music import GAMEPLAY, LOADING, play_music
    from env import MarioEnv
    from metrics import MetricsTracker
    from constants import TILE_SIZE
    from warmup import play_warmup

    ranking_file = ranking_path or _default_time_trial_ranking_path()
    ranking_data = _load_time_trial_ranking(ranking_file)
    ranking_entries = list(ranking_data.get("entries", []))

    if infinite_mode:
        run_mode, level_ids = "infinite", []
    elif levels:
        run_mode, level_ids = "levels", [level.level_id for level in levels]
        map_path = levels[0].path
    else:
        run_mode = "map"
        level_ids = [Path(map_path).name] if isinstance(map_path, (str, Path)) else []
    board = _ranking_board({"mode": run_mode, "levels": level_ids})
    board_lines = _ranking_lines(_board_entries(ranking_entries, board))
    level_idx = 0
    levels_cleared = 0
    progress_px = 0.0

    initial_time_seconds = max(1.0, float(initial_time_seconds))
    lives_total = max(1, int(lives_total))
    bonus_time_coin_seconds = max(0.0, float(bonus_time_coin_seconds))
    bonus_time_kill_seconds = max(0.0, float(bonus_time_kill_seconds))
    bonus_time_blue_pipe_seconds = max(0.0, float(bonus_time_blue_pipe_seconds))
    current_player_name = str(agent_name or agent_hash or "human_player").strip() or "human_player"

    run_id = f"human-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    registry = _get_registry()
    registry.record_run_start(
        agent_name=current_player_name,
        mode="human_play",
        run_id=run_id,
        case_id=case_id,
        metadata={"infinite_mode": infinite_mode, "objective": "survive"},
    )

    api_client: Optional[WorldGenerationApiClient] = None
    alpha_streams: Optional[List[InfiniteLane]] = None
    current_alpha_idx: int = 0
    rare_pipe_rng = random.Random(rare_pipe_seed)
    rare_pipe_state: Dict[str, Any] = {
        "seen": {"red": False, "blue": False},
        "miss": {"red": 0, "blue": 0},
    }

    warmup_bonus = 0.0

    # Open the window and reset the renderer before world-generation bootstrap.
    # This guarantees survival/freeplay UI startup is independent of API latency.
    env: Optional[MarioEnv] = None
    if infinite_mode:
        env = MarioEnv(
            map_path=(map_path if map_path is not None else _default_preview_map_path()),
            obs_mode="rgb",
            render_mode="human",
            fps=fps,
        )
        _configure_hud(env, infinite_mode)
        env.reset()

    if infinite_mode:
        normalized_alphas = (
            _full_interval_alpha_schedule(pipe_alpha_step)
            if alpha_full_interval
            else _normalize_alpha_schedule(alpha_schedule)
        )
        if not api_base_url:
            api_base_url = "http://127.0.0.1:8000"
        if not pool_request_payload:
            pool_request_payload = {
                "example_code": ['1-1','1-2','1-3','2-1','3-1','3-3','4-2','4-3','6-3','8-1'],
                "Level_Len": 40,
                "module": 40,
                "batch_size": 1,
                "epochs": 10,
                "use_grammar_degree_grid": True,
                "grammar_min_degree": 2,
                "grammar_end_out_degree": 2,
                "grammar_bulk_repeats": 1,
                "grammar_max_attempts": 256,
            }
            pool_request_payload.setdefault("run_id", run_id)
        api_client = WorldGenerationApiClient(api_base_url)

        def build_worlds() -> List[InfiniteLane]:
            api_client.wait_until_ready()
            if instance_id:
                lanes = _build_streams_for_provided_instance(
                    api_client=api_client,
                    instance_id=instance_id,
                    agent_name=current_player_name,
                    request_payload=pool_request_payload,
                    alpha_schedule=normalized_alphas,
                    prefetch_levels=prefetch_levels,
                    alpha_window_size=alpha_window_size,
                )
            else:
                lanes = _build_alpha_streams(
                    api_client=api_client,
                    agent_name=current_player_name,
                    base_request_payload=pool_request_payload,
                    alpha_schedule=normalized_alphas,
                    prefetch_levels=prefetch_levels,
                    alpha_window_size=alpha_window_size,
                )
            _prime_lane_state(
                lanes[0],
                rare_pipe_replace_rate=rare_pipe_replace_rate,
                rare_pipe_blue_share=rare_pipe_blue_share,
                rare_pipe_rng=rare_pipe_rng,
                rare_pipe_state=rare_pipe_state,
                rare_pipe_guarantee_window=rare_pipe_guarantee_window,
            )
            return lanes

        # The player earns match time in the warm-up while the worlds are generated.
        print("Generating the first worlds; play the warm-up meanwhile...")
        bootstrap = _run_in_daemon_thread(build_worlds, name="worldgen-human-bootstrap")
        play_music(LOADING)
        try:
            warmup = play_warmup(env, bootstrap, lambda: _keyboard_actions(pygame))
        except BaseException:
            api_client.close()
            env.close()
            raise
        if warmup.outcome != "ready":
            api_client.close()
            retry = False
            if warmup.outcome == "failed":
                error = bootstrap.exception()
                print(f"World generation failed: {error}")
                retry = _intermission_wait(
                    env=env,
                    title="World Generation Failed",
                    summary_lines=[str(error)[:90], f"API: {api_base_url}"],
                    ranking_lines=[],
                    timer_deadline=time.monotonic() + 3600.0,
                    fps=fps,
                    primary_label="TRY AGAIN",
                    secondary_label="",
                ).action in ("continue", "restart")
            env.close()
            registry.record_run_complete(
                agent_name=current_player_name,
                mode="human_play",
                run_id=run_id,
                case_id=case_id,
                metrics={"outcome": f"warmup_{warmup.outcome}"},
            )
            return run_survival_time_trial(**call_args) if retry else None
        alpha_streams = bootstrap.result()
        warmup_bonus = warmup.bonus_seconds
    else:
        if map_path is None:
            raise ValueError("map_path is required when not in infinite mode")
        initial_time_seconds = 300 * max(1, len(levels or []))
        current_map = map_path

    if env is None:
        env = MarioEnv(map_path=current_map, obs_mode="rgb", render_mode="human", fps=fps)
        _configure_hud(env, infinite_mode)
    if infinite_mode and alpha_streams:
        _load_lane_into_env(env, alpha_streams[current_alpha_idx])
    if levels:
        env.level_id = levels[0].level_id
    tracker = MetricsTracker(keep_steps=True)

    timer_deadline = time.monotonic() + initial_time_seconds + warmup_bonus
    lives_used = 0
    bonus_time_total = warmup_bonus
    coins_total = 0
    kills_total = 0
    rare_pipe_uses_total = 0
    reward_total = 0.0
    tries: List[Dict[str, Any]] = []
    run_end_reason = "completed"
    restart_requested = False
    loop_finished = False

    life_started_at = time.monotonic()
    life_start_remaining = initial_time_seconds + warmup_bonus
    life_coins = 0
    life_kills = 0
    life_rare_pipe_uses = 0
    life_bonus = 0.0
    life_reward = 0.0
    life_finalized = False

    last_coins = 0
    last_kills = 0

    def hold(**kwargs: Any) -> HoldHudResult:
        """Show an intermission; selected levels rank by time, so menus pause their clock."""
        nonlocal timer_deadline
        started = time.monotonic()
        result = _intermission_wait(
            env=env, timer_deadline=started + 3600.0, fps=fps, **kwargs
        )
        if levels:
            timer_deadline += time.monotonic() - started
        return result

    def overlay_lines(remaining: float) -> List[str]:
        if levels:
            context = f"LEVEL  {levels[level_idx].name} ({level_idx + 1}/{len(levels)})"
        else:
            alpha = float(alpha_streams[current_alpha_idx].alpha) if alpha_streams else 0.0
            context = f"ALPHAx10  {alpha * 10.0:0.1f}"
        return [
            f"TIMER  {_format_clock(remaining)}",
            context,
            f"LIVES  {max(0, lives_total - lives_used)}/{lives_total}",
        ]

    def append_life(reason: str, status: str) -> None:
        nonlocal life_finalized
        if life_finalized:
            return
        life_finalized = True
        remaining = max(0.0, timer_deadline - time.monotonic())
        survived = max(0.0, life_start_remaining - remaining)
        tries.append(
            {
                "try": len(tries) + 1,
                **({"level": levels[level_idx].level_id} if levels else {}),
                "status": status,
                "reason": reason,
                "survived_seconds": float(survived),
                "coins": int(life_coins),
                "kills": int(life_kills),
                "rare_pipe_uses": int(life_rare_pipe_uses),
                "bonus_time_seconds": float(life_bonus),
                "reward": float(life_reward),
                "remaining_seconds_after_try": float(remaining),
            }
        )

    def make_entry() -> Dict[str, Any]:
        remaining = max(0.0, timer_deadline - time.monotonic())
        survived = max(0.0, initial_time_seconds + bonus_time_total - remaining)
        return {
            "player": current_player_name,
            "timestamp": _iso_now(),
            "objective": "survive",
            "mode": run_mode,
            "levels": level_ids,
            **(
                {"levels_cleared": levels_cleared, "progress_px": float(progress_px)}
                if levels else {}
            ),
            "survived_seconds": float(survived),
            "initial_time_seconds": float(initial_time_seconds),
            "bonus_time_seconds": float(bonus_time_total),
            **({"warmup_bonus_seconds": float(warmup_bonus)} if infinite_mode else {}),
            "remaining_seconds": float(remaining),
            "lives_total": int(lives_total),
            "lives_used": int(lives_used),
            "lives_left": int(max(0, lives_total - lives_used)),
            "coins": int(coins_total),
            "kills": int(kills_total),
            "rare_pipe_uses": int(rare_pipe_uses_total),
            "total_reward": float(reward_total),
            "tries": list(tries),
        }

    try:
        obs, _ = env.reset()
        if infinite_mode and warmup.big:
            from physics import try_grow_mario

            try_grow_mario(env._gs.mario, env._gs.tilemap)
            obs = env._make_obs()
        tracker.new_episode()
        if infinite_mode and alpha_streams:
            _schedule_alpha_refills(
                alpha_streams=alpha_streams,
                current_idx=current_alpha_idx,
                prefetch_levels=prefetch_levels,
            )

        try:
            env.set_overlay_box_lines(overlay_lines(life_start_remaining))
        except Exception:
            pass

        print("=" * 50)
        mode_info = " (Infinite Runner)" if infinite_mode else ""
        print(f"  Mario RL - Time Trial Survival{mode_info}")
        print("  Controls: <-/->/A/D move, down/S crouch/pipe, Z/Space jump, X/Shift/Ctrl run")
        if levels:
            print(f"  Objective: clear {', '.join(level.name for level in levels)}")
        else:
            print("  Objective: survive as long as possible before the clock reaches zero")
        print("=" * 50)

        if levels:
            start_summary = [
                f"{len(levels)} level(s): {', '.join(level.name for level in levels[:5])}"
                + (", ..." if len(levels) > 5 else ""),
                f"Clear them with {lives_total} lives and a shared timer",
                "Ranking: levels cleared, then distance, then time",
            ]
        else:
            start_summary = [f"Objective: survive with {lives_total} lives and a shared timer"]
            if infinite_mode:
                start_summary += [
                    f"Warm-up: +{warmup_bonus:.0f}s earned (best combo x{warmup.best_combo}), "
                    f"clock starts at {_format_clock(life_start_remaining)}",
                    f"Blue pipes add +{bonus_time_blue_pipe_seconds:.0f}s when available",
                    "Dying keeps the difficulty: only the pipes change it",
                ]
        start_hold = hold(
            title="Ready to Run",
            summary_lines=start_summary,
            ranking_lines=board_lines,
            editable_label="PLAYER NAME",
            initial_text=current_player_name,
            primary_label="PLAY",
            secondary_label="RESTART" if infinite_mode else "",
            show_controls=True,
        )
        current_player_name = str(start_hold.text or current_player_name).strip() or "human_player"
        _rename_lane_agent_names(alpha_streams, current_player_name)
        if infinite_mode:
            # Time earned in the warm-up is not spent on this menu.
            timer_deadline = time.monotonic() + life_start_remaining
        if start_hold.action == "restart":
            restart_requested = True
            run_end_reason = "restart"
            running = False
        elif start_hold.action == "quit":
            run_end_reason = "quit"
            running = False
        else:
            running = True
            play_music(GAMEPLAY)

        episode = 1
        total_steps = 0
        levels_completed = 0
        tiles_appended = 0
        pipe_cooldown = 0

        while running:
            now = time.monotonic()
            remaining = max(0.0, timer_deadline - now)
            if remaining <= 0.0:
                run_end_reason = "timeout"
                append_life(reason="timeout", status="TIMEOUT")
                break

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    run_end_reason = "quit"
                    running = False
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE):
                    run_end_reason = "quit"
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_F3:
                    _toggle_debug(env)

            if not running:
                break

            actions = _keyboard_actions(pygame)
            action_idx = _actions_to_idx(actions)
            obs, reward, done, trunc, info = env.step_with_actions(actions)
            tracker.record(action_idx, reward, info)
            reward_total += float(reward)
            life_reward += float(reward)
            progress_px = max(progress_px, float(info.get("mario_x", 0.0) or 0.0))
            total_steps += 1

            current_coins = int(info.get("coins", last_coins))
            current_kills = int(info.get("kills", last_kills))
            gained_coins = max(0, current_coins - last_coins)
            gained_kills = max(0, current_kills - last_kills)

            if gained_coins > 0:
                add = gained_coins * bonus_time_coin_seconds
                timer_deadline += add
                bonus_time_total += add
                life_bonus += add
                coins_total += gained_coins
                life_coins += gained_coins
            if gained_kills > 0:
                add = gained_kills * bonus_time_kill_seconds
                timer_deadline += add
                bonus_time_total += add
                life_bonus += add
                kills_total += gained_kills
                life_kills += gained_kills

            last_coins = current_coins
            last_kills = current_kills

            if pipe_cooldown > 0:
                pipe_cooldown -= 1

            if pipe_cooldown == 0 and info.get("pipe_entry") in ("red", "blue"):
                travel_started = time.monotonic()
                try:
                    pipe_color = str(info.get("pipe_entry", ""))
                    transported, current_alpha_idx = _transport_via_pipe(
                        env,
                        alpha_streams,
                        current_alpha_idx,
                        pipe_color,
                        fps=fps,
                        rare_pipe_replace_rate=rare_pipe_replace_rate,
                        rare_pipe_blue_share=rare_pipe_blue_share,
                        rare_pipe_rng=rare_pipe_rng,
                        rare_pipe_state=rare_pipe_state,
                        rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                    )
                    if transported:
                        pipe_cooldown = max(18, fps // 3)
                        if pipe_color == "blue":
                            timer_deadline += bonus_time_blue_pipe_seconds
                            bonus_time_total += bonus_time_blue_pipe_seconds
                            life_bonus += bonus_time_blue_pipe_seconds
                        rare_pipe_uses_total += 1
                        life_rare_pipe_uses += 1
                        obs = env.render() if env.render_mode == "rgb_array" else obs
                except RuntimeError as e:
                    print(f"  Pipe transport failed: {e}")
                finally:
                    # The clock stands still inside the pipe.
                    timer_deadline += time.monotonic() - travel_started

            if infinite_mode:
                if alpha_streams:
                    _schedule_alpha_refills(
                        alpha_streams=alpha_streams,
                        current_idx=current_alpha_idx,
                        prefetch_levels=prefetch_levels,
                    )
                    _prime_preview_lanes(
                        alpha_streams=alpha_streams,
                        current_idx=current_alpha_idx,
                        rare_pipe_replace_rate=rare_pipe_replace_rate,
                        rare_pipe_blue_share=rare_pipe_blue_share,
                        rare_pipe_rng=rare_pipe_rng,
                        rare_pipe_state=rare_pipe_state,
                        rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                    )
                mario_col = int(env._gs.mario.cx // TILE_SIZE)
                remaining_tiles = env._gs.tilemap.width - mario_col
                if _append_is_due(
                    alpha_streams, current_alpha_idx, remaining_tiles, append_trigger_tiles
                ):
                    try:
                        if not alpha_streams:
                            raise RuntimeError("alpha streams not initialized")
                        current_lane = alpha_streams[current_alpha_idx]
                        next_chunk = _pull_next_chunk(
                            current_lane.stream,
                            rare_pipe_replace_rate=rare_pipe_replace_rate,
                            rare_pipe_blue_share=rare_pipe_blue_share,
                            rare_pipe_rng=rare_pipe_rng,
                            refill_target=prefetch_levels,
                            rare_pipe_state=rare_pipe_state,
                            rare_pipe_guarantee_window=rare_pipe_guarantee_window,
                        )
                        added = _append_level_to_env(env, next_chunk)
                        current_lane.chunks_appended += 1
                        current_lane.tiles_appended += added
                        _save_env_to_lane(env, current_lane)
                        tiles_appended += added
                        levels_completed += 1
                    except RuntimeError as e:
                        print(f"  Failed to append next chunk: {e}")

            remaining = max(0.0, timer_deadline - time.monotonic())
            env.set_hud_extra_line("")

            try:
                env.set_overlay_box_lines(overlay_lines(remaining))
                env.set_overlay_alert(remaining <= _LOW_TIME_SECONDS)
            except Exception:
                pass

            if done or trunc:
                ep_rec = tracker.end_episode(info)
                status = "WON" if ep_rec.won else ("TRUNCATED" if trunc else "DIED")
                append_life(reason=status.lower(), status=status)
                advanced = bool(levels and ep_rec.won)
                if advanced:
                    levels_cleared += 1
                    progress_px = 0.0
                else:
                    lives_used += 1
                lives_left = max(0, lives_total - lives_used)

                remaining = max(0.0, timer_deadline - time.monotonic())
                print(
                    f"[Life {lives_used}] {status} | time={_format_clock(remaining)} "
                    f"| reward={life_reward:.1f} | bonus=+{bonus_time_total:.1f}s | lives_left={lives_left}"
                )

                if advanced and levels_cleared == len(levels):
                    run_end_reason = "completed"
                    break
                if remaining <= 0.0:
                    run_end_reason = "timeout"
                    break
                if lives_left <= 0:
                    run_end_reason = "lives_exhausted"
                    break

                if advanced:
                    level_idx += 1
                    next_line = f"Next level: {levels[level_idx].name} ({level_idx + 1}/{len(levels)})"
                else:
                    next_line = f"Next life: {lives_used + 1}/{lives_total}"
                hold_result = hold(
                    title="Level Cleared" if advanced else "Retry Ready",
                    summary_lines=[
                        next_line,
                        # Without levels the clock keeps running, so it is shown live.
                        *([f"Time left: {_format_clock(remaining)}"] if levels else []),
                        f"Coins: {life_coins}",
                        f"Kills: {life_kills}",
                        f"Bonus time: +{life_bonus:.0f}s",
                        f"Last life reward: {life_reward:.1f}",
                    ],
                    ranking_lines=board_lines,
                    clock_deadline=None if levels else timer_deadline,
                    primary_label="NEXT LEVEL" if advanced else "NEXT TRY",
                    secondary_label="RESTART",
                )
                if hold_result.action == "restart":
                    restart_requested = True
                    run_end_reason = "restart"
                    break
                if hold_result.action == "quit":
                    run_end_reason = "quit"
                    break

                if advanced:
                    obs, _ = env.reset(map_path=levels[level_idx].path)
                    env.level_id = levels[level_idx].level_id
                else:
                    # The same world again: only the pipes change the difficulty.
                    obs, _ = env.reset()
                tracker.new_episode()
                episode += 1
                pipe_cooldown = 0

                life_started_at = time.monotonic()
                life_start_remaining = max(0.0, timer_deadline - life_started_at)
                life_coins = 0
                life_kills = 0
                life_rare_pipe_uses = 0
                life_bonus = 0.0
                life_reward = 0.0
                life_finalized = False
                last_coins = 0
                last_kills = 0

        current_episode = getattr(tracker, "_current", None)
        if current_episode is not None and int(getattr(current_episode, "steps", 0)) > 0:
            tracker.end_episode({})

        if not life_finalized and (run_end_reason in ("quit", "timeout") or total_steps > 0):
            append_life(reason=run_end_reason, status=run_end_reason.upper())

        loop_finished = True
    finally:
        # The window stays open for the Game Over screen of a run that ended normally.
        if not loop_finished or run_end_reason in ("restart", "quit"):
            env.close()
        if alpha_streams:
            for alpha_stream in alpha_streams:
                alpha_stream.stream.close()
        if api_client is not None:
            api_client.close()

    if restart_requested:
        registry.record_run_complete(
            agent_name=current_player_name,
            mode="human_play",
            run_id=run_id,
            case_id=case_id,
            metrics={"outcome": "restarted"},
        )
        return run_survival_time_trial(**{**call_args, "agent_name": current_player_name})

    if start_hold.action == "quit":
        # Nothing was played, so there is nothing to rank.
        registry.record_run_complete(
            agent_name=current_player_name,
            mode="human_play",
            run_id=run_id,
            case_id=case_id,
            metrics={"outcome": "quit_before_start"},
        )
        return

    final_entry = make_entry()
    final_entry["tries"] = list(tries)
    previous_entries = _board_entries(ranking_entries, board)
    previous_rank = _rank_position(previous_entries, current_player_name) if previous_entries else None
    ranking_entries.append(final_entry)
    ordered = _sorted_ranking_entries(_board_entries(ranking_entries, board))
    rank = next(idx for idx, row in enumerate(ordered, start=1) if row is final_entry)

    _save_time_trial_ranking(ranking_file, ranking_entries)
    metrics_file = _human_record_path("metrics_human.csv", ranking_file)
    replay_file = _human_record_path("replay_human_last.json", ranking_file)
    tracker.save_csv(metrics_file)
    tracker.save_replay(replay_file)
    registry.register(
        artifact_kind="metrics_csv",
        artifact_path=metrics_file,
        case_id=case_id,
        run_id=run_id,
        agent_name=current_player_name,
        mode="human_play",
    )
    registry.register(
        artifact_kind="replay",
        artifact_path=replay_file,
        case_id=case_id,
        run_id=run_id,
        agent_name=current_player_name,
        mode="human_play",
    )
    registry.register(
        artifact_kind="ranking",
        artifact_path=ranking_file,
        case_id=case_id,
        run_id=run_id,
        agent_name=current_player_name,
        mode="human_play",
        metrics={"rank": rank, "total": len(ordered)},
    )
    registry.record_run_complete(
        agent_name=current_player_name,
        mode="human_play",
        run_id=run_id,
        case_id=case_id,
        metrics={
            "survived_seconds": final_entry["survived_seconds"],
            "bonus_time_seconds": final_entry["bonus_time_seconds"],
            "remaining_seconds": final_entry["remaining_seconds"],
            "rank": rank,
            "total": len(ordered),
        },
    )

    rank_change_message = _format_rank_change_message(previous_rank, rank, len(ordered))
    final_summary_lines = [
        f"Run ended: {run_end_reason}",
        f"Survived: {final_entry['survived_seconds']:.1f}s",
        f"Bonus time: +{final_entry['bonus_time_seconds']:.1f}s",
        f"Remaining: {final_entry['remaining_seconds']:.1f}s",
        f"Current rank: #{rank}/{len(ordered)}",
    ]
    if levels:
        final_summary_lines.insert(1, f"Levels cleared: {levels_cleared}/{len(levels)}")
    if previous_rank not in (None, 0) and previous_rank != rank:
        final_summary_lines.append(rank_change_message)

    if run_end_reason != "quit":
        final_hold = hold(
            title="Game Over" if run_end_reason != "completed" else "All Levels Cleared",
            summary_lines=final_summary_lines,
            ranking_lines=_ranking_lines(ordered),
            highlight_rank=rank,
            primary_label="PLAY AGAIN",
            secondary_label="",
        )
        env.close()
        if final_hold.action != "quit":
            return run_survival_time_trial(**{**call_args, "agent_name": current_player_name})

    print(f"Run ended: {run_end_reason}")
    print(
        f"Time Trial result: survived={final_entry['survived_seconds']:.1f}s "
        f"bonus=+{final_entry['bonus_time_seconds']:.1f}s "
        f"remaining={final_entry['remaining_seconds']:.1f}s "
        f"rank=#{rank}/{len(ordered)}"
    )
    print(f"Ranking file updated: {ranking_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-playable Mario RL")
    parser.add_argument("map", nargs="?", help="Path to a .txt tile map outside the Domains selection")
    parser.add_argument("--levels", "--level", nargs="+", default=[], metavar="LEVEL",
                        help="Domains level(s) to play in order, e.g. --levels 1-1 4-2 gen_n-2_A")
    parser.add_argument("--domain", nargs="+", default=[], metavar="DOMAIN",
                        help="Play every level of these domains (overworld, underground, athletic, all)")
    parser.add_argument("--list-levels", action="store_true",
                        help="List the Domains levels and exit")
    parser.add_argument("--fps", type=int, default=FPS, help="FPS (default: %(default)s)")
    parser.add_argument(
        "--objective",
        default="survive",
        choices=["survive", "freeplay"],
        help="Gameplay objective. 'survive' runs countdown time-trial mode (default: %(default)s)",
    )
    parser.add_argument(
        "--time-seconds",
        type=float,
        default=60.0,
        help="Initial time budget in seconds for survival mode (default: %(default)s)",
    )
    parser.add_argument(
        "--lives",
        type=int,
        default=5,
        help="Lives available in survival mode (clock keeps running) (default: %(default)s)",
    )
    parser.add_argument(
        "--bonus-coin-seconds",
        type=float,
        default=3.0,
        help="Time bonus per coin in survival mode (default: %(default)s)",
    )
    parser.add_argument(
        "--bonus-kill-seconds",
        type=float,
        default=5.0,
        help="Time bonus per enemy kill in survival mode (default: %(default)s)",
    )
    parser.add_argument(
        "--bonus-rare-pipe-seconds",
        type=float,
        default=20,
        help="Time bonus when entering a blue pipe in survival mode (default: %(default)s)",
    )
    parser.add_argument(
        "--ranking-path",
        default=_default_time_trial_ranking_path(),
        help="Path to survival ranking JSON file (default: history/human_time_trial_ranking.json)",
    )
    parser.add_argument("--infinite", action="store_true",
                        help="Enable infinite runner mode (creates new instance if --instance-id not provided)")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000",
                        help="World generation API base URL (default: %(default)s)")
    parser.add_argument("--instance-id", help="Map elite instance ID (optional; new instance created if not provided)")
    parser.add_argument("--agent-name", default="human_player",
                        help="Agent name identifier for pool manager (default: %(default)s)")
    parser.add_argument("--agent-hash", default=None,
                        help="Deprecated alias for --agent-name")
    parser.add_argument(
        "--case-id",
        default=None,
        help="Optional identifier grouping this run with others for comparison/reporting",
    )
    parser.add_argument("--log-schema", action="store_true",
                        help="Persist human episodes to the structured SQLite experiment store")
    parser.add_argument("--save-trajectories", action="store_true",
                        help="Save per-step gzip JSONL sidecars and enable structured logging")
    parser.add_argument("--schema-store", default="checkpoints/experiments.sqlite3",
                        help="SQLite database for structured episode data")
    parser.add_argument(
        "--alphas",
        default="0.0, 0.1",
        help="Comma-separated alpha schedule (used only when --alpha-full-interval is disabled)",
    )
    parser.add_argument(
        "--alpha-full-interval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use full [0,1] alpha schedule with constant pipe step (default: %(default)s)",
    )
    parser.add_argument(
        "--pipe-alpha-step",
        type=float,
        default=0.1,
        help="Constant alpha step applied per rare pipe transition across [0,1] (default: %(default)s)",
    )
    parser.add_argument(
        "--alpha-window-size",
        type=float,
        default=0.2,
        help="Dynamic alpha window length used for each instance around schedule alpha (default: %(default)s)",
    )
    parser.add_argument("--level-len", type=int, default=40,
                        help="Level length for pool manager requests (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for pool manager requests (default: %(default)s)")
    parser.add_argument(
        "--grammar-degree-grid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use grammar-graph degree-constrained generation for map-elites chunks (default: %(default)s)",
    )
    parser.add_argument(
        "--grammar-min-degree",
        type=int,
        default=2,
        help="Minimum in/out degree for start (inner) grammar token candidates (default: %(default)s)",
    )
    parser.add_argument(
        "--grammar-end-out-degree",
        type=int,
        default=2,
        help="Minimum out-degree required for level ending grammar tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--grammar-bulk-repeats",
        type=int,
        default=1,
        help="How many full passes over eligible start tokens to seed archive diversity (default: %(default)s)",
    )
    parser.add_argument(
        "--grammar-max-attempts",
        type=int,
        default=64,
        help="Max constrained generation retries per candidate sample (default: %(default)s)",
    )
    parser.add_argument("--prefetch-levels", type=int, default=3,
                        help="How many chunks to prefetch and keep buffered (default: %(default)s)")
    parser.add_argument("--examples-per-world", type=int, default=5,
                        help="Original levels each difficulty is generated from, the first ones of the "
                             "game for easy worlds and the last ones for hard worlds; 0 uses all of them (default: %(default)s)")
    parser.add_argument("--append-trigger-tiles", type=int, default=30,
                        help="Append next chunk when <= N tiles remain ahead, at least 22 (default: %(default)s)")
    parser.add_argument(
        "--rare-pipe-rate",
        type=float,
        default=0.18,
        help="Chance to convert each generated normal pipe into red/blue rare pipe (default: %(default)s)",
    )
    parser.add_argument(
        "--rare-pipe-blue-share",
        type=float,
        default=0.5,
        help="Fraction of converted pipes that become blue (rest become red) (default: %(default)s)",
    )
    parser.add_argument(
        "--rare-pipe-seed",
        type=int,
        default=None,
        help="Optional RNG seed for deterministic rare-pipe placement",
    )
    parser.add_argument(
        "--rare-pipe-guarantee-window",
        type=int,
        default=6,
        help="Force missing red/blue rare pipe if absent for this many pulled chunks (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.list_levels:
        for level in _domain_levels():
            print(f"{level.domain:<12} {level.name}")
        return
    if sum((bool(args.map), bool(args.levels or args.domain), args.infinite)) > 1:
        parser.error("choose only one of: a map path, --levels/--domain, --infinite")
    try:
        levels = _resolve_levels(args.levels, args.domain)
    except ValueError as exc:
        parser.error(str(exc))

    is_survive_mode = str(args.objective).strip().lower() == "survive"
    if is_survive_mode and (args.log_schema or args.save_trajectories):
        parser.error("structured logging and trajectory sidecars currently support freeplay mode")

    if not (args.infinite or args.map or levels):
        picked = _select_levels_ui(_domain_levels())
        if picked is None:
            return
        levels = picked
        args.infinite = not picked

    if args.infinite:
        alphas = None
        if not args.alpha_full_interval:
            alphas = [float(value) for value in str(args.alphas).split(",") if value.strip()]
        pool_request_payload = {
            "example_code": ['1-1','1-2','1-3','2-1','3-1','3-3','4-1','4-2','5-1','5-3','6-1','6-2','6-3','7-1','8-1'],
            "examples_per_world": max(0, args.examples_per_world),
            "Level_Len": args.level_len,
            "module": args.level_len,
            "batch_size": args.batch_size,
            "epochs": 10,
            "use_grammar_degree_grid": bool(args.grammar_degree_grid),
            "grammar_min_degree": max(1, int(args.grammar_min_degree)),
            "grammar_end_out_degree": max(1, int(args.grammar_end_out_degree)),
            "grammar_bulk_repeats": max(1, int(args.grammar_bulk_repeats)),
            "grammar_max_attempts": max(16, int(args.grammar_max_attempts)),

        }
        if is_survive_mode:
            run_survival_time_trial(
                infinite_mode=True,
                api_base_url=args.api_url,
                instance_id=args.instance_id,
                agent_name=(args.agent_name or args.agent_hash),
                case_id=args.case_id,
                pool_request_payload=pool_request_payload,
                alpha_schedule=alphas,
                alpha_full_interval=bool(args.alpha_full_interval),
                pipe_alpha_step=max(0.01, min(1.0, args.pipe_alpha_step)),
                alpha_window_size=max(0.0, min(1.0, args.alpha_window_size)),
                prefetch_levels=args.prefetch_levels,
                append_trigger_tiles=args.append_trigger_tiles,
                rare_pipe_replace_rate=max(0.0, min(1.0, args.rare_pipe_rate)),
                rare_pipe_blue_share=max(0.0, min(1.0, args.rare_pipe_blue_share)),
                rare_pipe_seed=args.rare_pipe_seed,
                rare_pipe_guarantee_window=max(1, args.rare_pipe_guarantee_window),
                initial_time_seconds=args.time_seconds,
                lives_total=args.lives,
                bonus_time_coin_seconds=args.bonus_coin_seconds,
                bonus_time_kill_seconds=args.bonus_kill_seconds,
                bonus_time_blue_pipe_seconds=args.bonus_rare_pipe_seconds,
                ranking_path=args.ranking_path,
                fps=args.fps,
            )
        else:
            run(
                infinite_mode=True,
                api_base_url=args.api_url,
                instance_id=args.instance_id,
                agent_name=(args.agent_name or args.agent_hash),
                case_id=args.case_id,
                pool_request_payload=pool_request_payload,
                alpha_schedule=alphas,
                alpha_full_interval=bool(args.alpha_full_interval),
                pipe_alpha_step=max(0.01, min(1.0, args.pipe_alpha_step)),
                alpha_window_size=max(0.0, min(1.0, args.alpha_window_size)),
                prefetch_levels=args.prefetch_levels,
                append_trigger_tiles=args.append_trigger_tiles,
                rare_pipe_replace_rate=max(0.0, min(1.0, args.rare_pipe_rate)),
                rare_pipe_blue_share=max(0.0, min(1.0, args.rare_pipe_blue_share)),
                rare_pipe_seed=args.rare_pipe_seed,
                rare_pipe_guarantee_window=max(1, args.rare_pipe_guarantee_window),
                fps=args.fps,
                schema_store_path=args.schema_store if args.log_schema or args.save_trajectories else None,
                save_trajectories=args.save_trajectories,
            )
    else:
        if is_survive_mode:
            run_survival_time_trial(
                map_path=args.map,
                levels=levels,
                infinite_mode=False,
                api_base_url=args.api_url,
                instance_id=args.instance_id,
                agent_name=(args.agent_name or args.agent_hash),
                case_id=args.case_id,
                alpha_schedule=None,
                initial_time_seconds=args.time_seconds,
                lives_total=args.lives,
                bonus_time_coin_seconds=args.bonus_coin_seconds,
                bonus_time_kill_seconds=args.bonus_kill_seconds,
                bonus_time_blue_pipe_seconds=args.bonus_rare_pipe_seconds,
                ranking_path=args.ranking_path,
                fps=args.fps,
            )
        else:
            run(
                map_path=args.map, levels=levels, case_id=args.case_id, fps=args.fps,
                schema_store_path=args.schema_store if args.log_schema or args.save_trajectories else None,
                save_trajectories=args.save_trajectories,
            )


def _keyboard_actions(pygame: Any) -> Dict[str, bool]:
    """Read the held keys as the action dict of ``MarioEnv.step_with_actions``."""
    if not hasattr(pygame, "key"):
        return {"right": False, "left": False, "down": False, "jump": False, "run": False}
    keys = pygame.key.get_pressed()
    return {
        "right": keys[pygame.K_RIGHT] or keys[pygame.K_d],
        "left": keys[pygame.K_LEFT] or keys[pygame.K_a],
        "down": keys[pygame.K_DOWN] or keys[pygame.K_s],
        "jump": keys[pygame.K_z] or keys[pygame.K_SPACE],
        "run": (
            keys[pygame.K_x] or keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
            or keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL]
        ),
    }


def _actions_to_idx(actions: dict, action_map: Optional[List[dict]] = None) -> int:
    """Map controls to an action, with down taking priority for crouch/pipe input."""
    if action_map is None:
        try:
            from .env import ACTION_MAP_EXTENDED
        except ImportError:
            from env import ACTION_MAP_EXTENDED
        action_map = ACTION_MAP_EXTENDED
    pressed = frozenset(key for key, value in actions.items() if value)
    if 'down' in pressed:
        pressed = frozenset({'down'})
    reverse = {
        frozenset(key for key, value in action.items() if value): index
        for index, action in enumerate(action_map)
    }
    try:
        return reverse[pressed]
    except KeyError as exc:
        raise ValueError(f"Unsupported action combination: {sorted(pressed)}") from exc


if __name__ == "__main__":
    main()
