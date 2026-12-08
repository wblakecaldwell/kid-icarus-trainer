"""Draws the whole real stage 1 beside the map the player is sent of it, with the blocks never tested marked.

Run from the repository root:
    venv/bin/python -m experiments.probes.stage1_map_picture [COLUMNS_OF_SCREENS] [outlines=no]

Renders the full real Stage 1 in multi-column layout alongside its generated block map
to inspect which tile IDs are mapped vs ignored.

The stage is cut into COLUMNS_OF_SCREENS columns (4 unless told otherwise), the
bottom of the stage at the bottom of the first column, going on from the bottom
of the next. In each column, the game's picture is on the left and the map on
the right, at the same scale, so a box of the map sits level with its block. A
number at the bottom of each screen, in both halves, is the screen's place in
the stage's list (0 is the bottom).

The picture is painted as picture_level.py paints the gym's levels: each screen
of the stage is shown to the game as a stage's first screen, a picture of every
kind of block is cut out of what the game draws, and the blocks are pasted where
the stage's layout has them. It shows the ground only: no Pit, enemies or items.
The map is block_map.stage_blocks as a new run is shown it (start_door "solid",
log run 79), coloured as in the model-view videos; "stood here" and "off screen"
depend on play and are not drawn.

Red outlines, in both halves: blocks of a kind never tested in log run 49 (22
kinds were tried there; the door's lower blocks 29 and 52 are counted as
tested, being doors). The map shows these as nothing. Writes
gym-levels/stage1-picture-and-map.png beside repo/ (the game's graphics, so not
committed) and prints the untested kinds, how many of each, and where. With
outlines=no omits the red outlines and writes stage1-picture-and-map-plain.png.
"""

import collections
import sys

import numpy as np

from experiments.fake_levels import level as levels
from experiments.fake_levels.picture_level import ENLARGE, HIDDEN, OUT, PIT_CELLS, STATUS_CELLS, Painter
from experiments.probes.common import write_png
from experiments.record_video import MAP_COLOURS
from experiments.train_screen import block_map

# Log run 49: 11 hold him, 2 are thin floors, 9 he falls through. 29 and 52 are the lower blocks of the two doors.
TESTED = {0x59, 0x58, 0x53, 0x5B, 0x5C, 0x50, 0x5A, 0x54, 0x51, 0x55, 0x56, 0x40, 0x48,
          0x08, 0x0A, 0x11, 0x13, 0x30, 0x32, 0x02, 0x04, 0x31, 0x29, 0x52}
EMPTY = 0x00
RED, GAP, LINE = (255, 30, 30), 8, (50, 50, 50)
DIGITS = {  # 3 wide by 5 tall
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111"}


def stage_screens(painter):
    """Stage 1's screens as the game lists them, bottom first: (colour byte, pieces) each, and the map's kinds.

    The painter's memory is the game's at the frame the layout arrives (picture_level.Painter), before it
    shows any screen of its own."""
    screens, entry = [], levels.STAGE_LIST
    while True:
        pointer = painter._byte(entry) | painter._byte(entry + 1) << 8
        if pointer == 0xFFFF:
            break
        screens.append(painter.read_screen(pointer))
        entry += 2
    painter.emulator.load(painter.layout)
    kinds = block_map.stage_blocks(painter.emulator, "solid")   # bottom row first, as a new run's player is shown it
    return screens, kinds


def write_number(picture, number, bottom, left):
    scale = 4
    for place, digit in enumerate(str(number)):
        for index, on in enumerate(DIGITS[digit]):
            if on == "1":
                top = bottom - 5 * scale + index // 3 * scale
                across = left + place * 4 * scale + index % 3 * scale
                picture[top:top + scale, across:across + scale] = (255, 255, 255)


def outline(picture, top, left, size):
    picture[top:top + 2, left:left + size] = RED
    picture[top + size - 2:top + size, left:left + size] = RED
    picture[top:top + size, left:left + 2] = RED
    picture[top:top + size, left + size - 2:left + size] = RED


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    columns_of_screens = int(words[0]) if words else 4
    outlines = options.get("outlines", "yes") != "no"
    painter = Painter()
    screens, kinds = stage_screens(painter)
    for colour, pieces in screens:   # every kind of block the stage has, cut out as the game draws it
        painter.learn(colour, pieces)
    grids = [painter.grid(pieces) for _, pieces in screens]
    assert kinds.shape[0] == len(screens) * levels.ROWS

    untested = collections.defaultdict(list)
    for number, grid in enumerate(grids):
        for (row, column), (block, _) in grid.items():
            if block != EMPTY and block not in TESTED:
                untested[block].append((number, row, column))
    missing = set()

    per_column = -(-len(screens) // columns_of_screens)
    box = levels.BLOCK
    screen_height, width = levels.ROWS * box, levels.COLUMNS * box
    part_width = 2 * width + GAP
    whole = np.full((per_column * screen_height, columns_of_screens * part_width + (columns_of_screens - 1) * 3 * GAP, 3),
                    30, np.uint8)
    for number, (grid, (_, pieces)) in enumerate(zip(grids, screens)):
        column, place = divmod(number, per_column)
        top = (per_column - 1 - place) * screen_height       # the stage's bottom at the bottom
        left = column * (part_width + 3 * GAP)
        picture = np.zeros((screen_height, width, 3), np.uint8)
        for (row, across), kind in grid.items():
            if kind in painter.cut:
                picture[row * box:(row + 1) * box, across * box:(across + 1) * box] = painter.cut[kind]
            else:
                missing.add(kind)
                picture[row * box:(row + 1) * box, across * box:(across + 1) * box] = (255, 0, 255)
        mapped = np.zeros((screen_height, width, 3), np.uint8)
        for row in range(levels.ROWS):
            stage_row = number * levels.ROWS + (levels.ROWS - 1 - row)
            for across in range(levels.COLUMNS):
                name = {block_map.SOLID: "solid", block_map.THIN: "thin floor", block_map.DOOR: "door"}.get(
                    int(kinds[stage_row, across]), "nothing")
                square = mapped[row * box:(row + 1) * box, across * box:(across + 1) * box]
                square[:] = LINE
                square[1:, 1:] = MAP_COLOURS[name]
        for (row, across), (block, _) in grid.items():
            if outlines and block != EMPTY and block not in TESTED:
                outline(picture, row * box, across * box, box)
                outline(mapped, row * box, across * box, box)
        for half in (picture, mapped):
            write_number(half, number, screen_height - 3, 3)
        whole[top:top + screen_height, left:left + width] = picture
        whole[top:top + screen_height, left + width + GAP:left + part_width] = mapped
        whole[top + screen_height - 1, left:left + part_width] = 90   # a line between screens

    OUT.mkdir(exist_ok=True)
    out = OUT / ("stage1-picture-and-map.png" if outlines else "stage1-picture-and-map-plain.png")
    write_png(out, whole.repeat(ENLARGE, axis=0).repeat(ENLARGE, axis=1))
    print(f"saved {out}: {len(screens)} screens in {columns_of_screens} columns")
    print(f"blocks never tested: {sum(len(where) for where in untested.values())}, of {len(untested)} kinds")
    for block, where in sorted(untested.items()):
        print(f"  block {block:02x}: {len(where)}, on screens {sorted({number for number, _, _ in where})}")
    if missing:
        print("no picture cut out for (block, colours):", sorted(missing), "- drawn in magenta")


if __name__ == "__main__":
    main()
