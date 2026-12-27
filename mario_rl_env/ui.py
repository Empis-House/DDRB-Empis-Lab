"""
ui.py – Look and widgets shared by the level selector, the menus and the HUD.

Everything is drawn straight on the given surface; nothing here keeps state
except the font cache.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, int, int]

BG: Color = (14, 19, 32)
PANEL: Color = (24, 33, 54)
FIELD: Color = (11, 16, 28)
FOCUS: Color = (46, 66, 110)
LINE: Color = (62, 82, 124)
TEXT: Color = (240, 244, 255)
MUTED: Color = (150, 166, 200)
ACCENT: Color = (255, 214, 92)
BLUE: Color = (124, 176, 255)
GREEN: Color = (88, 214, 136)
RED: Color = (255, 112, 112)
INK: Color = (10, 20, 26)

_FONT_NAMES = "consolas,dejavusansmono,menlo,couriernew"
_FONTS: Dict[Tuple[int, bool], "pygame.font.Font"] = {}


def font(size: int, bold: bool = False) -> "pygame.font.Font":
    """Cached interface font: looking up a system font on every frame is slow."""
    key = (size, bold)
    if key not in _FONTS:
        if not _FONTS:
            # Fonts are unusable after pygame.quit(); drop the cache then.
            pygame.register_quit(_FONTS.clear)
        _FONTS[key] = pygame.font.SysFont(_FONT_NAMES, size, bold=bold)
    return _FONTS[key]


def fit(value: str, face: "pygame.font.Font", width: int) -> str:
    """Shorten ``value`` with an ellipsis until it is at most ``width`` pixels wide."""
    if face.size(value)[0] <= width:
        return value
    while value and face.size(value + "…")[0] > width:
        value = value[:-1]
    return value + "…"


def wrap(value: str, face: "pygame.font.Font", width: int) -> List[str]:
    lines = [""]
    for word in value.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and face.size(longer)[0] > width:
            lines.append(word)
        else:
            lines[-1] = longer
    return [fit(line, face, width) for line in lines]


def text(surf: "pygame.Surface", value: str, pos: Tuple[int, int], size: int = 18,
         color: Color = TEXT, bold: bool = False, anchor: str = "topleft",
         width: Optional[int] = None) -> "pygame.Rect":
    """Draw one line with its ``anchor`` point at ``pos``."""
    face = font(size, bold)
    label = face.render(fit(value, face, width) if width else value, True, color)
    return surf.blit(label, label.get_rect(**{anchor: pos}))


def box(surf: "pygame.Surface", rect: "pygame.Rect", fill: Color = PANEL,
        border: Optional[Color] = LINE, radius: int = 12, alpha: int = 255) -> None:
    if alpha < 255:
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (*fill, alpha), layer.get_rect(), border_radius=radius)
        surf.blit(layer, rect)
    else:
        pygame.draw.rect(surf, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surf, border, rect, width=2, border_radius=radius)


def button(surf: "pygame.Surface", rect: "pygame.Rect", label: str, key: str = "",
           primary: bool = False, hover: bool = False) -> None:
    """A button that also tells which key does the same."""
    fill = GREEN if primary else PANEL
    if hover:
        fill = tuple(min(255, c + 28) for c in fill)
    box(surf, rect, fill, None if primary else LINE, radius=10)
    color = INK if primary else TEXT
    if not key:
        text(surf, label, rect.center, 18, color, True, "center", rect.w - 16)
        return
    key_w = font(13).size(key)[0]
    text(surf, label, (rect.x + 14, rect.centery), 18, color, True, "midleft", rect.w - key_w - 38)
    text(surf, key, (rect.right - 14, rect.centery), 13, INK if primary else MUTED, False, "midright")


def key_hints(surf: "pygame.Surface", hints: Sequence[Tuple[str, str]],
              pos: Tuple[int, int], width: int) -> None:
    """Draw ``(keys, meaning)`` pairs in a row; those that do not fit are left out."""
    x, y = pos
    for keys, meaning in hints:
        cap = pygame.Rect(x, y, font(13, True).size(keys)[0] + 14, 24)
        end = cap.right + 8 + font(14).size(meaning)[0]
        if end > pos[0] + width:
            return
        box(surf, cap, FIELD, LINE, radius=6)
        text(surf, keys, cap.center, 13, TEXT, True, "center")
        text(surf, meaning, (cap.right + 8, cap.centery), 14, MUTED, False, "midleft")
        x = end + 22


def facts(surf: "pygame.Surface", lines: Sequence[str], area: "pygame.Rect",
          size: int = 18) -> int:
    """
    Draw lines inside ``area`` and return the y below them. "Name: value" becomes a
    row with the value on the right when it fits; anything else is wrapped.
    """
    face, y = font(size), area.y
    row_h = face.get_height() + 8
    for line in lines:
        name, colon, value = line.partition(": ")
        if colon and len(name) <= 18 and face.size(f"{name}  {value}")[0] <= area.w:
            if y + row_h > area.bottom:
                break
            text(surf, name, (area.x, y), size, MUTED)
            text(surf, value, (area.right, y), size, TEXT, anchor="topright")
            y += row_h
            continue
        for part in wrap(line, face, area.w):
            if y + row_h > area.bottom:
                return y
            text(surf, part, (area.x, y), size)
            y += face.get_height() + 2
        y += 6
    return y
