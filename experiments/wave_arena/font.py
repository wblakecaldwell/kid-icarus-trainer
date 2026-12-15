"""Authentic Kid Icarus NES bitmap font, skull icon, HUD replacement, and wave banner renderer.

Reads the original 8x8 NES CHR font glyphs dynamically from the local Kid Icarus ROM
at runtime (PRG offsets 0x1000..0x149F) without embedding or committing any ROM bytes.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from src.emulator import rom_path

# PRG offsets (after 16-byte iNES header) of the native Kid Icarus 8x8 2bpp tile font.
_FONT_BASE = 0x1000
_TILE_BYTES = 16

# Tile index relative to _FONT_BASE for each supported character.
_CHAR_TILES = {
    **{str(d): d for d in range(10)},
    "?": 10,
    "=": 11,
    ",": 12,
    ".": 13,
    "!": 14,
    "-": 15,
    "'": 16,
    **{chr(ord("A") + i): 22 + i for i in range(26)},
    **{chr(ord("a") + i): 48 + i for i in range(26)},
}

# Authentic NES-palette RGB colors matching Kid Icarus's dark/underworld aesthetic.
COLOR_WHITE = (252, 252, 252)
COLOR_GOLD = (252, 188, 60)
COLOR_RED = (248, 56, 0)
COLOR_CYAN = (60, 188, 252)
COLOR_GREEN = (0, 184, 0)
COLOR_SHADOW = (0, 0, 0)
COLOR_PANEL_BG = (8, 8, 16)
COLOR_PANEL_BORDER = (252, 188, 60)
COLOR_BONE = (240, 240, 240)
COLOR_SKULL_SHADE = (188, 188, 188)

# 8x8 NES-style skull sprite (0=transparent, 1=bone white, 2=shade, 3=black outline/sockets).
_SKULL_PATTERN = (
    "00111100",
    "01111110",
    "11331331",
    "11331331",
    "11113111",
    "01122110",
    "00131310",
    "00000000",
)


def _decode_tile_mask(prg: bytes, tile_index: int) -> np.ndarray:
    """Decode one 8x8 2bpp NES tile into a boolean foreground mask (any non-zero plane bit)."""
    offset = _FONT_BASE + tile_index * _TILE_BYTES
    plane0 = prg[offset : offset + 8]
    plane1 = prg[offset + 8 : offset + 16]
    mask = np.zeros((8, 8), dtype=bool)
    for row in range(8):
        bits = plane0[row] | plane1[row]
        for col in range(8):
            if bits & (1 << (7 - col)):
                mask[row, col] = True
    return mask


@lru_cache(maxsize=2)
def load_font(rom: str | None = None) -> dict[str, np.ndarray]:
    """Load the authentic 8x8 Kid Icarus bitmap font from the local ROM file."""
    path = Path(rom) if rom else rom_path()
    raw = path.read_bytes()
    prg = raw[16:] if raw[:4] == b"NES\x1a" else raw
    glyphs: dict[str, np.ndarray] = {" ": np.zeros((8, 8), dtype=bool)}
    for ch, idx in _CHAR_TILES.items():
        glyphs[ch] = _decode_tile_mask(prg, idx)
    # Synthesize ':', '/', and '+' cleanly in the native 8x8 pixel style.
    colon = np.zeros((8, 8), dtype=bool)
    colon[1:3, 3:5] = True
    colon[5:7, 3:5] = True
    glyphs[":"] = colon
    slash = np.zeros((8, 8), dtype=bool)
    for r in range(7):
        c = 6 - r
        slash[r, max(0, c - 1) : min(8, c + 1)] = True
    glyphs["/"] = slash
    plus = np.zeros((8, 8), dtype=bool)
    plus[1:6, 3:5] = True
    plus[3:5, 1:7] = True
    glyphs["+"] = plus
    return glyphs


def draw_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = COLOR_WHITE,
    shadow: tuple[int, int, int] | None = COLOR_SHADOW,
    scale: int = 1,
    rom: str | None = None,
) -> None:
    """Draw pixel-crisp text in the authentic Kid Icarus 8x8 font onto an RGB numpy canvas."""
    glyphs = load_font(rom)
    h, w, _ = canvas.shape
    step = 8 * scale
    for i, ch in enumerate(text):
        mask = glyphs.get(ch)
        if mask is None:
            mask = glyphs.get(ch.upper(), glyphs[" "])
        if scale > 1:
            mask = np.repeat(np.repeat(mask, scale, axis=0), scale, axis=1)
        gx = x + i * step
        gy = y
        if shadow is not None:
            _blit_mask(canvas, mask, gx + scale, gy + scale, shadow, h, w)
        _blit_mask(canvas, mask, gx, gy, color, h, w)


def draw_centered_text(
    canvas: np.ndarray,
    text: str,
    y: int,
    color: tuple[int, int, int] = COLOR_WHITE,
    shadow: tuple[int, int, int] | None = COLOR_SHADOW,
    scale: int = 1,
    rom: str | None = None,
) -> None:
    """Draw text horizontally centered on the canvas."""
    width_px = len(text) * 8 * scale
    x = max(0, (canvas.shape[1] - width_px) // 2)
    draw_text(canvas, text, x, y, color=color, shadow=shadow, scale=scale, rom=rom)


def _blit_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
    color: tuple[int, int, int],
    h: int,
    w: int,
) -> None:
    mh, mw = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + mw), min(h, y + mh)
    if x0 >= x1 or y0 >= y1:
        return
    sub = mask[y0 - y : y1 - y, x0 - x : x1 - x]
    canvas[y0:y1, x0:x1][sub] = color


def draw_skull(canvas: np.ndarray, x: int, y: int, scale: int = 1) -> None:
    """Draw a crisp 8x8 NES-style skull icon at (x, y)."""
    palette = {
        "1": COLOR_BONE,
        "2": COLOR_SKULL_SHADE,
        "3": COLOR_SHADOW,
    }
    h, w, _ = canvas.shape
    for r, row in enumerate(_SKULL_PATTERN):
        for c, ch in enumerate(row):
            if ch == "0":
                continue
            py0, py1 = y + r * scale, y + (r + 1) * scale
            px0, px1 = x + c * scale, x + (c + 1) * scale
            if py1 <= 0 or px1 <= 0 or py0 >= h or px0 >= w:
                continue
            canvas[max(0, py0) : min(h, py1), max(0, px0) : min(w, px1)] = palette[ch]


def _fill_box(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg: tuple[int, int, int] = COLOR_PANEL_BG,
    border: tuple[int, int, int] | None = None,
) -> None:
    h, w, _ = canvas.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x0 >= x1 or y0 >= y1:
        return
    canvas[y0:y1, x0:x1] = bg
    if border is not None:
        canvas[y0, x0:x1] = border
        canvas[y1 - 1, x0:x1] = border
        canvas[y0:y1, x0] = border
        canvas[y0:y1, x1 - 1] = border


def draw_hud(
    frame: np.ndarray,
    round_num: int,
    round_deaths: int,
    *,
    is_fortress: bool = False,
    status_hint: str = "",
    rom: str | None = None,
) -> np.ndarray:
    """Replace the native NES top-left HP/heart counter with a skull death counter and show the round.

    - Top-left: Skull icon + number of times Pit has failed this round (replaces native HP/heart HUD).
    - Top-right: Current round number ("ROUND N").
    - Fortress bottom bar (y >= 192) is cleanly blacked out so the arena presentation stays uniform.
    """
    out = frame.copy()
    # Mask native top-left heart + 3 digits + pink HP bar (y=8..25, x=14..58).
    out[7:26, 12:62] = (0, 0, 0)
    if is_fortress:
        # Mask native Fortress bottom HUD bar ("STAGE 1-4 / BOSS 100" + Pit HP icons) below the floor cleanly.
        out[186:, :] = (0, 0, 0)

    # Top-left: Skull + failure count for this round.
    death_str = f"{round_deaths:02d}" if round_deaths < 100 else str(round_deaths)
    box_w = 14 + len(death_str) * 8 + 4
    _fill_box(out, 8, 6, 8 + box_w, 20, bg=(0, 0, 0))
    draw_skull(out, 11, 9)
    draw_text(out, death_str, 22, 9, color=COLOR_WHITE, rom=rom)

    # Top-right: Round counter ("ROUND 1", etc.).
    round_str = f"ROUND {round_num}"
    rx = out.shape[1] - len(round_str) * 8 - 10
    _fill_box(out, rx - 4, 6, out.shape[1] - 6, 20, bg=(0, 0, 0))
    draw_text(out, round_str, rx, 9, color=COLOR_GOLD, rom=rom)

    # Optional subtle center-top status tag for special objectives (e.g. Reaper hits/minions).
    if status_hint:
        hw = len(status_hint) * 8
        hx = (out.shape[1] - hw) // 2
        _fill_box(out, hx - 3, 6, hx + hw + 3, 20, bg=(0, 0, 0))
        draw_text(out, status_hint, hx, 9, color=COLOR_CYAN, rom=rom)

    return out


def draw_wave_banner(
    frame: np.ndarray,
    wave_num: int,
    enemy_name: str,
    *,
    show_fight: bool = True,
    subtitle: str = "",
    rom: str | None = None,
) -> np.ndarray:
    """Draw the pre-wave intro banner in authentic Kid Icarus font: 'Wave N, <enemy name>... FIGHT!'."""
    out = frame.copy()
    full_line = f"Wave {wave_num}, {enemy_name}... FIGHT!"
    lead_line = f"Wave {wave_num}, {enemy_name}..."

    # Fit cleanly inside 240px width (max 28 chars per line at 8px/char).
    if show_fight and len(full_line) <= 28:
        lines = [(full_line, COLOR_WHITE)]
        fight_inline = True
    else:
        lines = [(lead_line, COLOR_WHITE)]
        fight_inline = False
        if show_fight:
            lines.append(("FIGHT!", COLOR_GOLD))

    if subtitle:
        lines.append((subtitle, COLOR_CYAN))

    max_chars = max(len(t) for t, _ in lines)
    box_w = min(out.shape[1] - 8, max_chars * 8 + 16)
    line_h = 12
    box_h = len(lines) * line_h + 12
    x0 = (out.shape[1] - box_w) // 2
    y0 = 76
    _fill_box(out, x0, y0, x0 + box_w, y0 + box_h, bg=COLOR_PANEL_BG, border=COLOR_PANEL_BORDER)

    for idx, (text, color) in enumerate(lines):
        ty = y0 + 8 + idx * line_h
        if fight_inline and idx == 0:
            # Color the lead portion white and "FIGHT!" bright gold/red while keeping one unified line.
            prefix = f"Wave {wave_num}, {enemy_name}... "
            suffix = "FIGHT!"
            start_x = (out.shape[1] - len(text) * 8) // 2
            draw_text(out, prefix, start_x, ty, color=COLOR_WHITE, rom=rom)
            draw_text(out, suffix, start_x + len(prefix) * 8, ty, color=COLOR_GOLD, rom=rom)
        else:
            draw_centered_text(out, text, ty, color=color, rom=rom)
    return out


def draw_flash_banner(
    frame: np.ndarray,
    title: str,
    subtitle: str = "",
    color: tuple[int, int, int] = COLOR_RED,
    rom: str | None = None,
) -> np.ndarray:
    """Draw a brief centered status banner (e.g. 'HIT! RETRY' or 'WAVE CLEAR!')."""
    out = frame.copy()
    lines = [(title, color)]
    if subtitle:
        lines.append((subtitle, COLOR_WHITE))
    max_chars = max(len(t) for t, _ in lines)
    box_w = min(out.shape[1] - 12, max_chars * 8 + 16)
    box_h = len(lines) * 12 + 12
    x0 = (out.shape[1] - box_w) // 2
    y0 = 84
    _fill_box(out, x0, y0, x0 + box_w, y0 + box_h, bg=COLOR_PANEL_BG, border=color)
    for idx, (text, c) in enumerate(lines):
        draw_centered_text(out, text, y0 + 8 + idx * 12, color=c, rom=rom)
    return out
