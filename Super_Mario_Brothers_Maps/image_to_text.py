"""
Generalised SMB level-image -> tile-map conversion.

Drop-in replacement for the block ``_image_tile_features`` ...
``process_original_levels`` of the original module (the row-level feature
extractors ``Structure``, ``Landing_Search``, ... are untouched and not repeated
here).  Public entry points:

* :func:`process_original_levels`   same name / first two arguments as before
* :func:`evaluate_generalization`   leave-one-level-out accuracy on the labelled corpus

What changed with respect to the first version
----------------------------------------------
The old classifier compared raw RGB tiles with one *mean* template per
character per level, so it only worked for palettes it had seen.  Here:

1. Every tile is described by features that do not depend on the palette:
   a foreground mask (pixels that differ from the *local* background colour)
   and the foreground's luminance, both min-max normalised inside the tile and
   in absolute terms.
2. The background colour is estimated per tile column from single-colour tiles,
   so levels whose background changes (sky -> black, ...) are handled.
3. The reference "bank" holds every distinct labelled tile of every labelled
   level (not 32 blank samples and one mean per character), so clouds, hills,
   bushes, tree trunks, ... are all known examples of ``-``.
4. Classification is nearest-neighbour per character class, which also gives a
   runner-up and a confidence ratio.  The least certain tiles are written to
   ``No_Checked/_review/<level>.csv`` to speed up manual checking.
"""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# Constants (paths are identical to the original module)
# ---------------------------------------------------------------------------
_MODULE_DIR: Path = Path(__file__).resolve().parent          # world_generation/
_PROJECT_ROOT: Path = _MODULE_DIR.parent                     # repo root
_MAPS_DIR: Path = _PROJECT_ROOT / "Super_Mario_Brothers_Maps"
_LEVELS_DIR: Path = _MAPS_DIR / "Processed"
_ORIGINAL_LEVELS_DIR: Path = _MAPS_DIR / "Original"
_UNCHECKED_LEVELS_DIR: Path = _LEVELS_DIR / "No_Checked"
_REVIEW_DIR: Path = _UNCHECKED_LEVELS_DIR / "_review"

_TILE_SIZE = 16
_LEVEL_HEIGHT = 14
_IMAGE_ROW_OFFSET = 1                                   # text row = image row + 1
_EXPECTED_ROWS = _LEVEL_HEIGHT - _IMAGE_ROW_OFFSET      # tile rows read from a PNG
_BLANK = "-"

_POOL = 2                    # 16x16 tile -> 8x8 descriptor cells (tolerates 1px shifts)
_COLOR_TOLERANCE = 6         # per-channel tolerance when comparing with the background
_GRAY_BLOCK_MIN_PIXELS = _TILE_SIZE * _TILE_SIZE // 2
_LAVA_RGB = (216, 40, 0)
_LAVA_MIN_PIXELS = _TILE_SIZE * _TILE_SIZE // 2
_FIRE_BAR_ORIGIN_RGB = (200, 76, 12)
_FIRE_BAR_ORIGIN_MIN_PIXELS = 100
_FIRE_BAR_JUNCTION_MIN_PIXELS = 15

# Relative weight of every descriptor block.  The squared distance between two
# tiles is  sum_b  weight_b**2 * MSE_b,  so distances live roughly in [0, 1].
# Change these and re-run evaluate_generalization() to ablate.
FEATURE_WEIGHTS = {
    "mask": 1.0,        # where is foreground (non-background) pixel?
    "relative": 1.0,    # luminance min-max normalised inside the tile's foreground
    "absolute": 0.5,    # plain luminance of the foreground
}

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# ---------------------------------------------------------------------------
# Image -> tiles -> palette-invariant descriptors
# ---------------------------------------------------------------------------

def _read_tiles(image_path: Path) -> np.ndarray:
    """Read a PNG as an ``(grid_h, grid_w, T, T, 3)`` uint8 array of tiles."""
    with Image.open(image_path) as source:
        pixels = np.array(source.convert("RGB"), dtype=np.uint8)
    grid_h, grid_w = pixels.shape[0] // _TILE_SIZE, pixels.shape[1] // _TILE_SIZE
    if grid_h == 0 or grid_w == 0:
        raise ValueError(f"Image is smaller than one {_TILE_SIZE}px tile: {image_path}")
    pixels = pixels[: grid_h * _TILE_SIZE, : grid_w * _TILE_SIZE]
    return pixels.reshape(grid_h, _TILE_SIZE, grid_w, _TILE_SIZE, 3).transpose(0, 2, 1, 3, 4)


def _pack_rgb(rgb: np.ndarray) -> np.ndarray:
    """Pack an ``(..., 3)`` uint8 array into one int64 per colour."""
    rgb = rgb.astype(np.int64)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def _column_backgrounds(tiles: np.ndarray) -> np.ndarray:
    """Estimate the background colour of every tile column -> ``(grid_w, 3)``.

    A tile made of a single colour can only be empty background (SMB has no
    solid-colour blocks), so the most frequent colour among such "flat" tiles of
    a column is that column's background.  Columns without any flat tile inherit
    the nearest estimate on their left (or on their right at the level start).
    """
    grid_w = tiles.shape[1]
    corner = tiles[:, :, 0, 0, :]
    spread = np.abs(tiles.astype(np.int16) - corner[:, :, None, None, :].astype(np.int16))
    flat = spread.max(axis=(2, 3, 4)) <= _COLOR_TOLERANCE
    packed = _pack_rgb(corner)

    found = np.full(grid_w, -1, dtype=np.int64)
    for x in range(grid_w):
        keys = packed[flat[:, x], x]
        if keys.size:
            values, counts = np.unique(keys, return_counts=True)
            found[x] = values[np.argmax(counts)]

    valid = found >= 0
    if not valid.any():                       # no flat tile at all: global mode
        values, counts = np.unique(_pack_rgb(tiles.reshape(-1, 3)), return_counts=True)
        found[:] = values[np.argmax(counts)]
    else:
        first = int(np.argmax(valid))
        last = np.maximum.accumulate(np.where(valid, np.arange(grid_w), -1))
        found = found[np.where(last < 0, first, last)]

    return np.stack(
        [(found >> 16) & 255, (found >> 8) & 255, found & 255], axis=1
    ).astype(np.uint8)


def _pool(plane: np.ndarray) -> np.ndarray:
    """Average-pool ``(N, T, T)`` by ``_POOL`` and flatten to ``(N, cells)``."""
    n, size, _ = plane.shape
    cells = size // _POOL
    return plane.reshape(n, cells, _POOL, cells, _POOL).mean(axis=(2, 4)).reshape(n, -1)


def _tile_descriptors(tiles: np.ndarray, backgrounds: np.ndarray) -> np.ndarray:
    """Palette-invariant descriptors of ``(N, T, T, 3)`` tiles -> ``(N, D)`` float32."""
    diff = np.abs(tiles.astype(np.int16) - backgrounds[:, None, None, :].astype(np.int16))
    foreground = diff.max(axis=-1) > _COLOR_TOLERANCE                 # (N, T, T)
    luminance = (tiles.astype(np.float32) @ _LUMA) / 255.0            # (N, T, T)

    has_fg = foreground.any(axis=(1, 2))
    low = np.where(foreground, luminance, np.inf).min(axis=(1, 2))
    high = np.where(foreground, luminance, -np.inf).max(axis=(1, 2))
    low = np.where(has_fg, low, 0.0)[:, None, None]
    span = (np.where(has_fg, high, 0.0)[:, None, None]) - low

    relative = np.where(span > 0.02, (luminance - low) / np.maximum(span, 1e-6), 0.5)
    relative = np.where(foreground, 0.3 + 0.7 * np.clip(relative, 0.0, 1.0), 0.0)
    absolute = np.where(foreground, 0.3 + 0.7 * luminance, 0.0)

    cells = (_TILE_SIZE // _POOL) ** 2
    planes = {
        "mask": foreground.astype(np.float32),
        "relative": relative.astype(np.float32),
        "absolute": absolute.astype(np.float32),
    }
    blocks = [_pool(planes[name]) * (FEATURE_WEIGHTS[name] / np.sqrt(cells)) for name in planes]
    return np.concatenate(blocks, axis=1).astype(np.float32)


def _gray_block_mask(tiles: np.ndarray) -> np.ndarray:
    """Return cells with at least half their pixels in visible grayscale."""
    channels = tiles.astype(np.int16)
    grayscale = (
        (channels.max(axis=-1) - channels.min(axis=-1) <= 10)
        & (channels.max(axis=-1) > 50)
    )
    return grayscale.sum(axis=(2, 3)) >= _GRAY_BLOCK_MIN_PIXELS


def _fire_bar_origin_mask(tiles: np.ndarray) -> np.ndarray:
    """Find fire-bar anchor tiles in both orange-block and gray-wall palettes."""
    origin_pixels = np.all(tiles == _FIRE_BAR_ORIGIN_RGB, axis=-1).sum(axis=(2, 3))
    origins = origin_pixels >= _FIRE_BAR_ORIGIN_MIN_PIXELS

    channels = tiles.astype(np.int16)
    grayscale_pixels = (
        (channels.max(axis=-1) - channels.min(axis=-1) <= 10)
        & (channels.max(axis=-1) > 50)
    ).sum(axis=(2, 3))
    red, green, blue = channels[..., 0], channels[..., 1], channels[..., 2]
    orange_pixels = (
        (red > 150) & (green > 40) & (green < 200) & (blue < 100)
    ).sum(axis=(2, 3))
    junctions = (
        (grayscale_pixels >= _GRAY_BLOCK_MIN_PIXELS)
        & (orange_pixels >= _FIRE_BAR_JUNCTION_MIN_PIXELS)
    )

    height, width = origins.shape
    padded_origins = np.pad(origins, ((1, 1), (2, 2)))
    near_origin = np.zeros_like(origins)
    for dy in range(3):
        for dx in range(5):
            near_origin |= padded_origins[dy:dy + height, dx:dx + width]
    junctions &= ~near_origin

    junction_origins = np.zeros_like(origins)
    for y, x in np.argwhere(junctions):
        y0, y1 = max(0, y - 1), min(height, y + 2)
        x0, x1 = max(0, x - 1), min(width, x + 2)
        nearby = junctions[y0:y1, x0:x1]
        scores = orange_pixels[y0:y1, x0:x1]
        best_score = scores[nearby].max()
        best_cells = np.argwhere(nearby & (scores == best_score))
        best_cell = min(
            ((int(yy + y0), int(xx + x0)) for yy, xx in best_cells),
            key=lambda cell: (cell[0], cell[1]),
        )
        if best_cell == (int(y), int(x)):
            junction_origins[y, x] = True

    return origins | junction_origins


def _unique_rows(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Indices of the first occurrence of each distinct uint8 row + inverse map."""
    rows = np.ascontiguousarray(rows)
    keys = rows.view(np.dtype((np.void, rows.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return first, inverse.ravel()


def _featurize_grid(tiles: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Describe every distinct (tile, background) pair of a tile grid.

    Returns:
        descriptors: ``(U, D)`` descriptors of the U distinct tiles.
        inverse:     ``(grid_h, grid_w)`` index of each grid cell into ``descriptors``.
        background:  the level's dominant background colour (informational).
    """
    grid_h, grid_w = tiles.shape[:2]
    n = grid_h * grid_w
    column_bg = _column_backgrounds(tiles)                              # (grid_w, 3)
    flat_bg = np.ascontiguousarray(np.broadcast_to(column_bg[None], (grid_h, grid_w, 3))).reshape(n, 3)
    flat_tiles = tiles.reshape(n, _TILE_SIZE, _TILE_SIZE, 3)

    first, inverse = _unique_rows(np.concatenate([flat_tiles.reshape(n, -1), flat_bg], axis=1))
    descriptors = _tile_descriptors(flat_tiles[first], flat_bg[first])

    colors, counts = np.unique(column_bg, axis=0, return_counts=True)
    background = tuple(int(v) for v in colors[np.argmax(counts)])
    return descriptors, inverse.reshape(grid_h, grid_w), background


# ---------------------------------------------------------------------------
# Labelled corpus -> reference bank
# ---------------------------------------------------------------------------

@dataclass
class _LabeledLevel:
    stem: str
    descriptors: np.ndarray      # (U, D)   distinct tile descriptors of the level
    cell_index: np.ndarray       # (h, w)   labelled cell -> row of ``descriptors``
    label_grid: np.ndarray       # (h, w)   '<U1' ground-truth characters
    background: Tuple[int, int, int]


@dataclass
class _Bank:
    descriptors: np.ndarray      # (B, D) float64, sorted by label
    sq_norms: np.ndarray         # (B,)
    classes: np.ndarray          # (C,) '<U1'
    class_starts: np.ndarray     # (C,) first row of every class in ``descriptors``


class _Prediction(NamedTuple):
    label: np.ndarray
    runner_up: np.ndarray
    distance: np.ndarray
    runner_up_distance: np.ndarray


def _load_labeled_levels() -> List[_LabeledLevel]:
    """Load every ``Processed/mario-*.txt`` that has a PNG twin in ``Original``."""
    levels: List[_LabeledLevel] = []
    for level_path in sorted(_LEVELS_DIR.glob("mario-*.txt")):
        image_path = _ORIGINAL_LEVELS_DIR / f"{level_path.stem}.png"
        if not image_path.is_file():
            continue
        tiles = _read_tiles(image_path)[:_EXPECTED_ROWS]
        text_rows = level_path.read_text(encoding="utf-8").splitlines()
        usable = text_rows[_IMAGE_ROW_OFFSET: _IMAGE_ROW_OFFSET + tiles.shape[0]]
        if not usable:
            continue
        height = len(usable)
        width = min(tiles.shape[1], min(len(row) for row in usable))
        if width == 0:
            continue
        if width != tiles.shape[1] or any(len(row) != width for row in usable):
            warnings.warn(
                f"{level_path.stem}: text is {min(len(r) for r in usable)}-"
                f"{max(len(r) for r in usable)} columns wide but the image has "
                f"{tiles.shape[1]}; only the overlapping area is used for training.",
                stacklevel=2,
            )
        descriptors, inverse, background = _featurize_grid(tiles)
        levels.append(
            _LabeledLevel(
                stem=level_path.stem,
                descriptors=descriptors,
                cell_index=inverse[:height, :width],
                label_grid=np.array([list(row[:width]) for row in usable]),
                background=background,
            )
        )

    if not levels:
        raise FileNotFoundError(
            f"No matching PNG/text training pairs found in "
            f"{_ORIGINAL_LEVELS_DIR} and {_LEVELS_DIR}"
        )
    return levels


def _make_bank(levels: Sequence[_LabeledLevel], excluded_stems: Collection[str] = ()) -> _Bank:
    """Collect every distinct labelled (tile, character) example into one bank."""
    descriptor_parts: List[np.ndarray] = []
    label_parts: List[np.ndarray] = []
    for level in levels:
        if level.stem in excluded_stems:
            continue
        characters, label_id = np.unique(level.label_grid.ravel(), return_inverse=True)
        pairs = np.unique(
            np.stack([level.cell_index.ravel(), label_id.ravel()], axis=1), axis=0
        )
        descriptor_parts.append(level.descriptors[pairs[:, 0]])
        label_parts.append(characters[pairs[:, 1]])

    if not descriptor_parts:
        raise ValueError(f"No training examples remain after excluding {sorted(excluded_stems)!r}")

    labels = np.concatenate(label_parts)
    order = np.argsort(labels, kind="stable")
    descriptors = np.concatenate(descriptor_parts)[order].astype(np.float64)
    classes, starts = np.unique(labels[order], return_index=True)
    return _Bank(descriptors, np.einsum("ij,ij->i", descriptors, descriptors), classes, starts)


def _classify_descriptors(
    descriptors: np.ndarray, bank: _Bank, batch_size: int = 512
) -> _Prediction:
    """Nearest-neighbour distance to every character class, in bounded batches."""
    queries = descriptors.astype(np.float64)
    query_sq = np.einsum("ij,ij->i", queries, queries)
    count, n_classes = len(queries), len(bank.classes)
    class_sq = np.empty((count, n_classes))

    for start in range(0, count, batch_size):
        chunk = slice(start, start + batch_size)
        sq = query_sq[chunk, None] + bank.sq_norms[None, :] - 2.0 * (queries[chunk] @ bank.descriptors.T)
        class_sq[chunk] = np.minimum.reduceat(np.maximum(sq, 0.0), bank.class_starts, axis=1)

    class_dist = np.sqrt(class_sq)
    order = np.argsort(class_dist, axis=1)
    rows = np.arange(count)
    best = order[:, 0]
    if n_classes > 1:
        second = order[:, 1]
        second_dist = class_dist[rows, second]
    else:
        second = best
        second_dist = np.full(count, np.inf)
    return _Prediction(
        bank.classes[best], bank.classes[second], class_dist[rows, best], second_dist
    )


def _classify_grid(tiles: np.ndarray, bank: _Bank) -> _Prediction:
    """Classify every cell of a tile grid -> arrays of shape ``(grid_h, grid_w)``."""
    descriptors, inverse, _ = _featurize_grid(tiles)
    unique_prediction = _classify_descriptors(descriptors, bank)
    return _Prediction(*(field[inverse] for field in unique_prediction))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_original_levels(
    source_dir: Optional[Path] = None,
    overwrite: bool = False,
    max_distance: Optional[float] = None,
    unknown_char: str = _BLANK,
    review_top_n: int = 100,
) -> List[Path]:
    """Convert PNGs in ``Original`` into text levels in ``Processed/No_Checked``.

    Works for palettes/themes that are absent from the labelled corpus because
    tiles are compared through palette-invariant descriptors (see module doc).
    PNG rows align one row below the text grid and outputs keep the 14-row
    format.  N-4 levels retain the bottom image rows so lava pits are included;
    their fire-bar origins are labelled ``F`` and lava remains blank.  When a
    PNG has a processed counterpart, that text file is excluded from the
    reference bank so the result is an honest out-of-sample conversion.

    Args:
        source_dir: Directory of PNG images. Defaults to ``Original``.
        overwrite: Replace generated files that already exist in ``No_Checked``.
        max_distance: If given, tiles whose nearest labelled example is farther
            than this (descriptor distance, roughly 0 = identical, ~1 = unrelated)
            become ``unknown_char`` instead of the nearest class. ``None`` keeps
            the nearest class; use the ``distance`` column of the review CSVs
            to pick a value.
        unknown_char: Character written for rejected tiles.
        write_review: Write ``No_Checked/_review/<level>.csv`` with the least
            certain tiles (``x``, ``text_row`` locate them in the text file).
        review_top_n: Number of tiles listed per review file.

    Returns:
        Paths of the newly written processed level files.
    """
    if source_dir is None:
        source_dir = _ORIGINAL_LEVELS_DIR
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"PNG source directory does not exist: {source_dir}")
    if len(unknown_char) != 1:
        raise ValueError("unknown_char must be a single character")

    image_paths = sorted(source_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {source_dir}")

    labeled_levels = _load_labeled_levels()
    labeled_stems = {level.stem for level in labeled_levels}
    full_bank = _make_bank(labeled_levels)
    _UNCHECKED_LEVELS_DIR.mkdir(parents=True, exist_ok=True)
    written_paths: List[Path] = []

    for image_path in image_paths:
        output_path = _UNCHECKED_LEVELS_DIR / f"{image_path.stem}.txt"
        if output_path.exists() and not overwrite:
            continue

        is_n4 = image_path.stem.startswith("mario-") and image_path.stem.endswith("-4")
        tiles = _read_tiles(image_path)
        if is_n4 and tiles.shape[0] > _EXPECTED_ROWS:
            tiles = tiles[-_EXPECTED_ROWS:]
        elif tiles.shape[0] != _EXPECTED_ROWS:
            warnings.warn(
                f"{image_path.name}: {tiles.shape[0]} tile rows found, "
                f"{_EXPECTED_ROWS} expected; check the vertical alignment "
                f"(rows beyond {_EXPECTED_ROWS} are ignored).",
                stacklevel=2,
            )
            tiles = tiles[:_EXPECTED_ROWS]

        bank = (
            _make_bank(labeled_levels, excluded_stems={image_path.stem})
            if image_path.stem in labeled_stems
            else full_bank
        )
        prediction = _classify_grid(tiles, bank)

        characters = prediction.label
        if max_distance is not None:
            characters = np.where(prediction.distance > max_distance, unknown_char, characters)

        if is_n4:
            gray_blocks = _gray_block_mask(tiles)
            characters = characters.copy()
            characters[gray_blocks & np.isin(characters, ("S", "?"))] = "X"

            characters[_fire_bar_origin_mask(tiles)] = "F"

            lava_pixels = np.all(tiles == _LAVA_RGB, axis=-1).sum(axis=(2, 3))
            characters[lava_pixels >= _LAVA_MIN_PIXELS] = _BLANK

        output_rows = np.full((_LEVEL_HEIGHT, tiles.shape[1]), _BLANK, dtype="<U1")
        output_rows[_IMAGE_ROW_OFFSET: _IMAGE_ROW_OFFSET + characters.shape[0]] = characters
        output_path.write_text(
            "\n".join("".join(row) for row in output_rows) + "\n", encoding="utf-8"
        )
        written_paths.append(output_path)
        
    warnings.warn("¡¡¡SO IMPORTANT!!!: process_original_levels is a support function which is no robust, every level should be checked manually")
    return written_paths


def evaluate_generalization(
    levels: Optional[Sequence[str]] = None,
    exclude_same_background: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Leave-one-level-out accuracy of the converter on the labelled corpus.

    Each labelled level is converted using a bank that does not contain it.

    Args:
        levels: Restrict the report to these levels (``"1-2"`` or ``"mario-1-2"``).
        exclude_same_background: Also drop every other level with the same
            dominant background colour from the bank.  This approximates
            "palette never seen before" (e.g. hold out 1-2 *and* 4-2 together)
            and is the stricter test of palette invariance.
        verbose: Print the table, the means and the most frequent confusions.

    Returns:
        One row per level: ``accuracy`` (all tiles), ``object_recall`` (tiles
        whose true character is not ``-``) and ``blank_false_positive`` (true
        ``-`` tiles predicted as something else; typical decoration failure).
    """
    labeled_levels = _load_labeled_levels()
    wanted = None
    if levels:
        wanted = {name if name.startswith("mario-") else f"mario-{name}" for name in levels}

    records = []
    confusions: Counter = Counter()
    for level in labeled_levels:
        if wanted is not None and level.stem not in wanted:
            continue
        excluded = {
            other.stem
            for other in labeled_levels
            if other.stem == level.stem
            or (exclude_same_background and other.background == level.background)
        }
        try:
            bank = _make_bank(labeled_levels, excluded)
        except ValueError:
            warnings.warn(f"{level.stem}: nothing left in the bank, skipped.")
            continue

        predicted = _classify_descriptors(level.descriptors, bank).label[level.cell_index]
        truth = level.label_grid
        hit = predicted == truth
        is_object = truth != _BLANK
        records.append(
            {
                "level": level.stem,
                "background": level.background,
                "tiles": int(hit.size),
                "accuracy": float(hit.mean()),
                "object_recall": float(hit[is_object].mean()) if is_object.any() else np.nan,
                "blank_false_positive": (
                    float((predicted[~is_object] != _BLANK).mean()) if (~is_object).any() else np.nan
                ),
            }
        )
        confusions.update(zip(truth[~hit].tolist(), predicted[~hit].tolist()))

    summary = pd.DataFrame(records).set_index("level")
    summary.attrs["confusions"] = confusions.most_common(15)
    if verbose:
        print(summary.round(3).to_string())
        print("\nmean:\n" + summary[["accuracy", "object_recall", "blank_false_positive"]].mean().round(3).to_string())
        print("\nmost frequent (true -> predicted) confusions:")
        for (true_char, pred_char), count in summary.attrs["confusions"]:
            print(f"  {true_char!r} -> {pred_char!r}: {count}")
    return summary