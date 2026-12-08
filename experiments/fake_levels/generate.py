"""Makes a random level of one-block platforms with long jumps between them.

Procedural level generator producing long jumps across one-block platforms so
the agent cannot rely on memorizing a fixed stage. The level is a
single path of blocks spiralling or zig-zagging up the stage, which wraps round
from one side to the other. Each seed gives a different level.

The jump sizes come from trying them in the game on made-up screens
(experiments/log.md run 41, `prove reach`): he moves 1 pixel a frame, a full
jump rises 44 pixels, he can stand with his position from 17 pixels left of a
block's left edge to 24 right of it, and a jump only starts from 1 left of the
edge to 12 right of it.
"""

from dataclasses import dataclass

import numpy as np

from experiments.fake_levels.level import BLOCK, COLUMNS, ROWS, WAY_IN, Piece

START_ROW, START_COLUMN = 3, 2   # the block under Pit when a stage begins, counting rows up from the bottom of the stage

# How far apart two blocks can be, in columns from left edge to left edge, for each
# number of rows the second is above the first: (long, longest going left, longest
# going right). "Longest" is the furthest that leaves him at least 6 pixels to spare,
# which is one or two of the player's choices; "long" is a column less. He gets about
# 4 pixels further going right than going left, so a level jump of 5 columns is only
# ever asked for going right. Three rows up is the most he can climb in one jump.
REACH = {
    3: (2, 3, 3),
    2: (3, 4, 4),
    1: (3, 4, 4),
    0: (4, 4, 5),
    -1: (4, 5, 5),
}
RISES = (3, 2, 1, 0, -1)
LAST_BLOCK = (0, 2)   # rows above the top of our screens, and column, of our last block: under the left end of the game's own platform
HEAD_ROOM_ROWS = 5  # no other block may be this many rows or fewer above where a jump starts, along its path: a full jump lifts his head over 4 rows


@dataclass(frozen=True)
class Block:
    row: int      # up from the bottom of the stage
    column: int


def make_path(seed, screens, longest_share=0.5, turn_share=0.2, rise=(0.1, 0.45, 0.3, 0.1, 0.05)):
    """The blocks of a level, in the order they are meant to be jumped.

    rise: how often the next block is 3 rows up, 2 up, 1 up, level, and 1 down.
    longest_share: how often a jump is the furthest he can make, and not one column less.
    turn_share: how often the path changes from going right to left or back.

    The last block is always in the same place, in the bottom row of the game's own
    screen above ours, two rows under the wide platform that screen begins with.
    """
    random = np.random.default_rng(seed)
    last = Block(screens * ROWS + LAST_BLOCK[0], LAST_BLOCK[1])
    path, corridors = [Block(START_ROW, START_COLUMN)], []
    direction = int(random.choice((-1, 1)))
    stuck = 0
    while path[-1] != last:
        here = path[-1]
        for attempt in range(60):
            up = int(random.choice(RISES, p=rise))
            kind = "longest" if random.random() < longest_share else "long"
            way = -direction if random.random() < turn_share else direction
            columns = REACH[up][0] if kind == "long" else REACH[up][1 if way < 0 else 2]
            there = Block(here.row + up, (here.column + way * columns) % COLUMNS)
            if attempt < 30 and last.row - here.row <= 3:
                # Near the top: finish on the last block if it is a jump away to the left.
                reach = REACH.get(last.row - here.row)
                if reach and (here.column - last.column) % COLUMNS in (reach[0], reach[1]):
                    there, way = last, -1
            if there.row <= START_ROW or (there.row >= last.row - 1 and there != last):
                continue
            corridor = _corridor(here, there, way)
            if any(block.row == there.row and _apart(block.column, there.column) < 3 for block in path):
                continue  # too close to an earlier block at the same level: it would make a short cut
            if any(_inside(block, corridor) for block in path[:-1]) or any(_inside(there, old) for old in corridors):
                continue
            path.append(there)
            corridors.append(corridor)
            direction = way
            break
        else:
            # Nowhere to go from here: take back the last few blocks and try another way.
            stuck += 1
            if stuck > 2000:
                raise ValueError(f"seed {seed}: could not finish the level")
            for _ in range(min(3, len(path) - 1)):
                path.pop()
                corridors.pop()
    return path


def way_in(screens):
    """Where the made-up part hands over: the left end of the game's own platform, as a block to stand on."""
    return Block((screens + 1) * ROWS - 1 - WAY_IN[0], WAY_IN[1])


def _apart(a, b):
    return min((a - b) % COLUMNS, (b - a) % COLUMNS)


def _corridor(here, there, way):
    """The space a jump passes through: the columns from one block to the other, and the rows above them."""
    columns = {(here.column + way * step) % COLUMNS for step in range(-1, _steps(here, there, way) + 2)}
    return columns, min(here.row, there.row) + 1, here.row + HEAD_ROOM_ROWS, {here, there}


def _steps(here, there, way):
    return ((there.column - here.column) * way) % COLUMNS


def _inside(block, corridor):
    columns, lowest, highest, ends = corridor
    return block not in ends and block.column in columns and lowest <= block.row <= highest


def to_screens(path, screens):
    """The path as level.install() wants it: our screens, bottom first, and the pieces to add to the game's own screen above them."""
    out = [[] for _ in range(screens + 1)]
    for block in path:
        out[block.row // ROWS].append(Piece(ROWS - 1 - block.row % ROWS, block.column))
    return out[:screens], out[screens]


def standing_altitude(block):
    """What the training setup's altitude reads when Pit stands on a block."""
    return BLOCK * (block.row + 1) + 6


def picture(path, screens):
    """The level as text, top first: # is a block, and the digits give the last figure of its place in the path."""
    place = {(block.row, block.column): index for index, block in enumerate(path)}
    lines = []
    for row in range(screens * ROWS, -1, -1):
        cells = "".join(str(place[row, column] % 10) if (row, column) in place else "." for column in range(COLUMNS))
        lines.append(f"{row:3d} {cells}" + ("  <- the bottom row of the game's own screen" if row == screens * ROWS else "  <- screen edge" if row % ROWS == 0 and row else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print(picture(make_path(seed, count), count))
