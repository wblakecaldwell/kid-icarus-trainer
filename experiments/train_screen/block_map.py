"""The "map" view: structured 18x16 centered block grid and six scalar state features.

The game's world is made of blocks 16 pixels square. The map is 18 rows by 16
columns of them, centred on Pit: the box his feet are in is always row 10,
column 8 (counting from 0), with 10 rows above that row and 7 below. It covers
the whole width of the screen, rolled round, as the stage wraps from one side
to the other. Each box is one of:

    nothing      empty, or drawn scenery he passes through (bushes, columns)
    solid        he stands on it, and it stops him from the side and from below
    thin floor   he stands on it, or crouches through it
    door         a door: the exit door or the door to a side room
    stood here   empty, and his feet were in it while he stood, earlier in this attempt (D-020)
    off screen   outside what the screen shows now; below the screen is death

It is sent as five layers of 0 or 1, one for each kind but "nothing" (a box
that is 0 in all five is nothing), so that the network does not take the
kinds for amounts. A door is a door even where he has stood. A box off the
screen is only that: what is in it is not shown, as the screen does not show it.

The six numbers, each scaled to between -1 and 1: where his feet are inside
their box, across and up (0 to 15 pixels); how far he moved since the last
choice, across and up (pixels, a jump is up to about 8); how far his feet are
above the bottom of the screen; his health.

The blocks come from the stage's layout in the game's memory (the list of
screens experiments/fake_levels/level.py writes the gym's levels into), read
when an attempt begins. Which blocks stop him is from log runs 49 and 64; a
block not listed below is taken as one he passes through. On the gym's levels
every block is listed. On the real stage 1, 47 blocks of six kinds never tried
(03, 09, 0c, 0d, 0e, 10; log run 80; the 75 of log run 74 could not be made
again) are treated as empty decoration.

The door Pit comes out of at the start of the real stage 1 is piece 25
(blocks 51 over 52); the exit door is piece 24, as in the gym, and the gym's
levels never hold piece 25 (gym_maker.py). With the setting view.start_door
"solid", piece 25 (closed start door) is rendered as a solid wall. The default, "door",
is kept for backwards compatibility with experiment 020.
"""

import numpy as np

from experiments.fake_levels import level as levels
from src import state as states

SOLID_BLOCKS = {0x51, 0x53, 0x54, 0x55, 0x56, 0x58, 0x59, 0x5A, 0x5B, 0x5C}
THIN_BLOCKS = {0x40, 0x48}
DOOR_BLOCKS = {0x50, 0x29, 0x51, 0x52}   # piece 24 (the exit door) is blocks 50 over 29; piece 25, also a door, 51 over 52
START_DOOR_BLOCKS = {0x51, 0x52}         # piece 25: on the real stage 1, only the door he starts beside (log run 78)
NOTHING, SOLID, THIN, DOOR = 0, 1, 2, 3
STAGE_LISTS = 0x7BF0   # where each stage's list of screens is, two bytes a stage (log run 120)
LAYERS = ("solid", "thin floor", "door", "stood here", "off screen")
ROWS_ABOVE, ROWS_BELOW, COLUMNS = 10, 7, 16    # rows above the row his feet are in, and below it
MAP_ROWS = ROWS_ABOVE + 1 + ROWS_BELOW
PIT_ROW, PIT_COLUMN = ROWS_ABOVE, COLUMNS // 2
BLOCK, SCREEN = 16, 240
FEET = 6            # his altitude reads this many pixels above the top of the block he stands on (generate.standing_altitude)
MOST_MOVE = 8       # pixels a step, for scaling his movement
NUMBERS = 6


def kind_of(block, start_door="door"):
    if start_door == "solid" and block in START_DOOR_BLOCKS:
        return SOLID
    if block in DOOR_BLOCKS:
        return DOOR
    if block in SOLID_BLOCKS:
        return SOLID
    if block in THIN_BLOCKS:
        return THIN
    return NOTHING


class Memory:
    """The game's memory, read once, with byte lookups by address."""

    def __init__(self, emulator):
        self.blocks = [(start, block) for start, block in emulator.memory().items()]

    def __getitem__(self, address):
        for start, block in self.blocks:
            if start <= address < start + len(block):
                return block[address - start]
        raise KeyError(address)


def stage_blocks(emulator, start_door="door"):
    """The kind of every block of the stage in memory: rows up from the stage's bottom, by 16 columns.

    start_door is "door" or "solid": how piece 25, the door he starts beside on the real stage 1, is shown."""
    memory = Memory(emulator)
    pieces = {}

    def piece_rows(piece):
        if piece not in pieces:
            address = memory[levels.PIECES + 2 * piece] | memory[levels.PIECES + 2 * piece + 1] << 8
            rows = []
            while memory[address] != 0xFF:
                count = memory[address]
                rows.append([memory[address + 1 + index] for index in range(count)])
                address += 1 + count
            pieces[piece] = rows
        return pieces[piece]

    # the stage now played: its list of screens is found through the game's table of lists (0x7BF0, two bytes a
    # stage: 0x7C1A for stage 1, 0x7C34 for stage 2; log run 120). For stage 1 that is levels.STAGE_LIST.
    stage = memory[0x0130]
    screens, entry = [], memory[STAGE_LISTS + 2 * stage] | memory[STAGE_LISTS + 2 * stage + 1] << 8
    while len(screens) < 64:
        pointer = memory[entry] | memory[entry + 1] << 8
        if pointer == 0xFFFF:
            break
        cells = np.zeros((levels.ROWS, levels.COLUMNS), np.uint8)
        address = pointer + 1
        while memory[address] != 0xFD:
            where, piece = memory[address], memory[address + 1]
            for down, row in enumerate(piece_rows(piece)):
                for across, block in enumerate(row):
                    if (where >> 4) + down < levels.ROWS and (where & 15) + across < levels.COLUMNS:
                        cells[(where >> 4) + down, (where & 15) + across] = kind_of(block, start_door)   # later pieces cover earlier ones
            address += 3
        screens.append(cells[::-1])   # bottom row first
        entry += 2
    return np.concatenate(screens) if screens else np.zeros((0, COLUMNS), np.uint8)


def feet(reading):
    """His feet: altitude in pixels above the stage's bottom, and across in pixels (the middle of him)."""
    return reading.height + SCREEN - reading.y - FEET, reading.x + 4


def layers(blocks, stood, reading):
    """The map: (5, 18, 16) of 0 or 1. `stood` is the environment's record of the boxes his feet have been in."""
    up, across = feet(reading)
    row, column = up // BLOCK, (across // BLOCK) % COLUMNS
    out = np.zeros((len(LAYERS), MAP_ROWS, COLUMNS), np.uint8)
    rows = row + ROWS_ABOVE - np.arange(MAP_ROWS)                  # the stage's rows, top of the map first
    columns = (column - PIT_COLUMN + np.arange(COLUMNS)) % COLUMNS
    inside = (rows >= 0) & (rows < len(blocks))
    kinds = np.zeros((MAP_ROWS, COLUMNS), np.uint8)
    kinds[inside] = blocks[rows[inside]][:, columns]
    for layer, kind in enumerate((SOLID, THIN, DOOR)):
        out[layer] = kinds == kind
    been = np.zeros((MAP_ROWS, COLUMNS), bool)
    known = (rows >= 0) & (rows < len(stood))
    been[known] = stood[rows[known]][:, columns]
    out[3] = been & (kinds == NOTHING)
    middles = rows * BLOCK + BLOCK // 2 + FEET                      # a box's middle, as an altitude reading would read it
    out[4] = ((middles < reading.height) | (middles >= reading.height + SCREEN))[:, None]
    out[:4] *= 1 - out[4]   # what is off the screen is shown as off screen only: he is not told more than the screen shows
    return out


def numbers(reading, before, health_full):
    """The six numbers. `before` is the reading at his last choice (the same as `reading` when an attempt begins)."""
    up, across = feet(reading)
    was_up, was_across = feet(before)
    moved_across = (across - was_across + 128) % 256 - 128       # the screen wraps round
    return np.clip(np.array([
        (across % BLOCK) / (BLOCK - 1) * 2 - 1,
        (up % BLOCK) / (BLOCK - 1) * 2 - 1,
        moved_across / MOST_MOVE,
        (up - was_up) / MOST_MOVE,
        (up - reading.height) / SCREEN * 2 - 1,
        min(reading.health, health_full) / health_full * 2 - 1,
    ], np.float32), -1, 1)
