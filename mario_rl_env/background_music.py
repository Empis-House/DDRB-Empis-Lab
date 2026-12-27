"""
background_music.py – Looping background music for human play.

Sound is optional: without an audio device or the MP3 files the game runs silent.
Credits for the tracks are in ``music/rights.txt``.
"""

from __future__ import annotations

import os
from pathlib import Path

_MUSIC_DIR = Path(__file__).resolve().parent / "music"
LOADING = _MUSIC_DIR / "rccrawlersfourlife-mario-type-beat-131248.mp3"
GAMEPLAY = _MUSIC_DIR / "howling_hound_music-retro-egyptian-theme-187380.mp3"

VOLUME = 0.4


def play_music(track: Path) -> None:
    """Loop ``track`` in place of the current one, until pygame quits."""
    import pygame

    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return  # nobody is watching, so nobody is listening
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(str(track))
        pygame.mixer.music.set_volume(VOLUME)
        pygame.mixer.music.play(loops=-1, fade_ms=500)
    except pygame.error as exc:
        print(f"Music disabled: {exc}")
