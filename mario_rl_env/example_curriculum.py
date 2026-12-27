"""
example_curriculum.py – Choose the example levels that shape each difficulty.

The generator can only recombine columns found in its example levels. They are
taken in the order of the original game: alpha 0 uses the first worlds and the
window advances until alpha 1 (10 on screen) uses the last ones. Consecutive
difficulties share most of their examples, so the change through a pipe is gradual.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

DEFAULT_WINDOW = 5


def _game_order(code: str) -> Tuple[int, ...]:
    """``"4-2"`` → ``(4, 2)``: world, then stage."""
    return tuple(int(part) for part in code.split("-"))


def examples_for_alpha(codes: Sequence[str], alpha: float, window: int = DEFAULT_WINDOW) -> List[str]:
    """
    The ``window`` consecutive examples that match ``alpha`` in [0, 1].
    All of them if ``window`` is 0 or covers the list.
    """
    codes = list(dict.fromkeys(codes))
    if window <= 0 or window >= len(codes):
        return codes
    ordered = sorted(codes, key=_game_order)
    start = round(min(1.0, max(0.0, float(alpha))) * (len(ordered) - window))
    return ordered[start:start + window]
