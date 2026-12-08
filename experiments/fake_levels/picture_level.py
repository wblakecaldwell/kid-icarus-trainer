"""Draws a whole made-up level as one tall picture, bottom of the level at the bottom.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.picture_level FIRST_SEED HOW_MANY [SCREENS]

The pictures go in `gym-levels/`, beside `repo/`, one for each seed. They hold
the game's graphics, so they are not committed.

The game only ever shows one screen at a time, so the picture is put together:
each kind of block is cut out of a real picture of the game showing it, and
pasted wherever the level's layout has that block. It shows the ground only.
Pit, enemies, doors and anything else the game adds while it is played are not
in it. The top two screens are the game's own (they hold the exit door).
"""

import sys
from pathlib import Path

import numpy as np

from experiments.fake_levels import generate, level
from experiments.fake_levels.level import BLOCK, COLUMNS, ROWS, Piece
from experiments.probes.common import write_png
from src import state as states
from src.emulator import Emulator

OUT = Path(__file__).resolve().parents[3] / "gym-levels"
MACROS = 0x799C   # each block's four tiles; used here only to tell which block is which
HIDDEN = 8        # the emulator leaves out this many pixels at each edge of the game's picture
ENLARGE = 2
PIT_CELLS = {(row, column) for row in (9, 10, 11) for column in (1, 2, 3)}   # where Pit is drawn when a stage begins
STATUS_CELLS = {(row, column) for row in (0, 1, 2, 3) for column in range(0, 6)}  # where health and hearts are drawn


class Painter:
    def __init__(self):
        self.emulator = Emulator()
        level.to_layout(self.emulator)
        self.layout = self.emulator.save()
        self.memory = self.emulator.memory()
        self.cut = {}  # (block, colours) -> its 16 by 16 picture
        self.top = self.read_screen(level.TOP_SCREEN)
        self.below = self.read_screen(level.BELOW_TOP)
        lone = (1, [Piece(row, column) for row, column in ((5, 8), (7, 10), (11, 2))])
        for colour, pieces in (lone, self.top, self.below):
            self.learn(colour, pieces)

    def _byte(self, address):
        return states._byte(self.memory, address)

    def piece_blocks(self, piece):
        """The rows of blocks a piece is made of."""
        address = self._byte(level.PIECES + 2 * piece) | self._byte(level.PIECES + 2 * piece + 1) << 8
        rows = []
        while self._byte(address) != 0xFF:
            count = self._byte(address)
            rows.append([self._byte(address + 1 + index) for index in range(count)])
            address += 1 + count
        return rows

    def read_screen(self, address):
        """One of the game's own screens: its colour byte and its pieces."""
        colour, pieces = self._byte(address), []
        address += 1
        while self._byte(address) != 0xFD:
            where = self._byte(address)
            pieces.append(Piece(where >> 4, where & 15, self._byte(address + 1), self._byte(address + 2)))
            address += 3
        return colour, pieces

    def grid(self, pieces):
        """Which block, in which colours, is in each cell of a screen; later pieces cover earlier ones, as in the game."""
        cells = {}
        for piece in pieces:
            for down, row in enumerate(self.piece_blocks(piece.piece)):
                for across, block in enumerate(row):
                    if piece.row + down < ROWS and piece.column + across < COLUMNS:
                        cells[piece.row + down, piece.column + across] = (block, piece.colours)
        return cells

    def learn(self, colour, pieces):
        """Show a screen as the first of a stage, and cut out a picture of each kind of block on it."""
        self.emulator.load(self.layout)
        # A block is put under the place Pit begins, or he falls and the game shows its "finished" screen.
        # A second, empty screen goes above: a stage of one screen alone comes up black.
        level.install(self.emulator, [pieces + [Piece(11, 2)], []], keep_exit=False)
        first = level.SCREENS + (level.TOP_SCREEN_END - level.TOP_SCREEN)
        level._poke(self.emulator, first, [colour])
        self.emulator.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES)
        shown = self.emulator.screen()
        cells = self.grid(pieces)
        for clear in (True, False):  # prefer cells with nothing drawn over them; fall back to any
            for (row, column), kind in cells.items():
                top, left = row * BLOCK - HIDDEN, column * BLOCK - HIDDEN
                if kind in self.cut or top < 0 or left < 0 or top + BLOCK > shown.shape[0] or left + BLOCK > shown.shape[1]:
                    continue
                if clear and (row, column) in PIT_CELLS | STATUS_CELLS:
                    continue
                self.cut[kind] = shown[top:top + BLOCK, left:left + BLOCK].copy()
        if not shown.any():
            raise RuntimeError("the game showed a black screen; nothing could be cut out of it")

    def screen_picture(self, pieces):
        picture = np.zeros((ROWS * BLOCK, COLUMNS * BLOCK, 3), np.uint8)
        for (row, column), kind in self.grid(pieces).items():
            if kind not in self.cut:
                raise KeyError(f"no picture of block {kind}")
            picture[row * BLOCK:(row + 1) * BLOCK, column * BLOCK:(column + 1) * BLOCK] = self.cut[kind]
        return picture

    def level_picture(self, seed, screens):
        ours, below_exit = generate.to_screens(generate.make_path(seed, screens), screens)
        stack = [self.screen_picture(pieces) for pieces in ours]
        stack += [self.screen_picture(self.below[1] + below_exit), self.screen_picture(self.top[1])]
        whole = np.concatenate(stack[::-1])
        return whole.repeat(ENLARGE, axis=0).repeat(ENLARGE, axis=1)


def main():
    first, how_many = int(sys.argv[1]), int(sys.argv[2])
    screens = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    painter = Painter()
    OUT.mkdir(exist_ok=True)
    seed, made = first, 0
    while made < how_many:
        try:
            picture = painter.level_picture(seed, screens)
        except ValueError as problem:
            print(f"seed {seed}: no level ({problem})")
        else:
            out = OUT / f"gym-level-seed-{seed:03d}.png"
            write_png(out, picture)
            print(f"saved {out.name}: {picture.shape[1]} by {picture.shape[0]} pixels, {len(generate.make_path(seed, screens)) - 1} jumps")
            made += 1
        seed += 1


if __name__ == "__main__":
    main()
