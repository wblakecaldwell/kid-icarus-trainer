"""Shared helpers for the game and emulator probes.

Probes are experiments: quick direct checks against the game. A finding counts
as a fact only once it is written up as a wiki entry. The ROM path defaults to
the copy beside the repository and is never copied into it.
"""

import hashlib
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro

REPO = Path(__file__).resolve().parents[2]
ROM = REPO.parent / "Kid Icarus.nes"
BUTTONS = retro.get_system_info("Nes")["buttons"]  # B, None, SELECT, START, UP, DOWN, LEFT, RIGHT, A
RAM_SIZE = 0x800


class Game:
    """One emulator, started from power-on. Only one can exist per process."""

    def __init__(self, rom=ROM):
        self.emu = retro.RetroEmulator(str(rom))
        self.data = retro.data.GameData()
        self.emu.configure_data(self.data)
        self.frame = 0

    def step(self, *pressed, frames=1):
        """Hold the named buttons for a number of frames."""
        mask = np.array([b in pressed for b in BUTTONS], dtype=np.uint8)
        for _ in range(frames):
            self.emu.set_button_mask(mask, 0)
            self.emu.step()
            self.frame += 1

    def ram(self):
        """The console's 2 KB of memory, addresses 0x0000 to 0x07FF."""
        self.data.update_ram()
        blocks = self.data.memory.blocks
        return b"".join(bytes(blocks[start]) for start in sorted(blocks) if start < RAM_SIZE)

    def cart_ram(self):
        """The cartridge's 8 KB of memory, addresses 0x6000 to 0x7FFF."""
        self.data.update_ram()
        blocks = self.data.memory.blocks
        return b"".join(bytes(blocks[start]) for start in sorted(blocks) if start >= 0x6000)

    def screen(self):
        return self.emu.get_screen().copy()

    def save(self):
        return self.emu.get_state()

    def load(self, state):
        self.emu.set_state(state)

    def digest(self):
        """A fingerprint of memory and screen together."""
        return hashlib.sha256(self.ram() + self.cart_ram() + self.screen().tobytes()).hexdigest()[:16]


def write_png(path, frame):
    """Save a screen as a PNG, using only the standard library."""
    height, width, _ = frame.shape
    raw = b"".join(b"\x00" + frame[y].tobytes() for y in range(height))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    )


def out_dir():
    """Where probes put screenshots: a path given on the command line, or none."""
    return Path(sys.argv[1]) if len(sys.argv) > 1 else None


def start_game(game, extra_idle=0):
    """From power-on, press Start twice to begin stage 1-1 and wait for control.

    extra_idle adds idle frames on the title screen before the first press.
    """
    game.step(frames=400 + extra_idle)
    game.step("START", frames=4)
    game.step(frames=60)
    game.step("START", frames=4)
    game.step(frames=320)


def scripted_play(game, seed, steps=150, hold=8):
    """Press a fixed pseudo-random series of buttons; the same seed gives the same series."""
    rng = np.random.default_rng(seed)
    choices = [(), ("RIGHT",), ("LEFT",), ("A",), ("B",), ("RIGHT", "A"), ("LEFT", "A"), ("UP", "B"), ("DOWN",)]
    for _ in range(steps):
        game.step(*choices[rng.integers(len(choices))], frames=hold)
