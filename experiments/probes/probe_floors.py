"""Which of the game's pieces can Pit stand on, and which does a crouch drop him through?

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_floors

Probes all first-world terrain pieces to classify standable solid and crouch-drop thin floors.
It covers the pieces of the first world only, the ones
stage 1's layout is built from.

Each piece in turn is written into an otherwise empty screen with one of its
top blocks where the block under Pit is when a stage begins, and a wide pink
floor three rows below to catch him. Then:

- nothing is pressed for a second. If he is below where the block would hold
  him, it does not hold him;
- if it held him, crouch is held for half a second and let go. If he is lower
  a second later, a crouch drops him through it.

Only the top row of a piece is tried, and only its first three blocks: Pit
begins in one fixed place, and a block with another above it cannot be stood
on there. Blocks never tried are listed at the end.

Pictures of each try go in `gym-levels/floors/`, beside `repo/`, one sheet for
each answer, in the order printed. They hold the game's graphics and are not
committed.
"""

from pathlib import Path

import numpy as np

from experiments.fake_levels import level
from experiments.fake_levels.level import BLOCK, EIGHT_BLOCKS, Piece
from experiments.fake_levels.picture_level import HIDDEN, MACROS
from experiments.probes.common import write_png
from src import state as states
from src.emulator import Emulator

OUT = Path(__file__).resolve().parents[3] / "gym-levels" / "floors"
PIECES_IN_TABLE = 0x2A        # the table of pieces runs up to the enemy tables: 42 pieces
UNDER_PIT = (11, 2)           # row and column of the block under Pit when a stage begins
CATCH_ROW = 14                # the bottom row of the screen: a floor here catches him
SCREEN = 240
STANDING = 70                 # what his altitude reads when he stands on the block under him at the start of a stage
HOLDS, DROPS, NOT_A_FLOOR = "holds him; a crouch does nothing", "holds him; a crouch drops him through", "does not hold him"
SHEET_NAMES = {HOLDS: "holds-him", DROPS: "crouch-drops-him", NOT_A_FLOOR: "does-not-hold-him"}


def altitude(reading):
    return reading.height + SCREEN - reading.y


def piece_blocks(memory, piece):
    """The rows of blocks a piece is made of."""
    byte = lambda address: states._byte(memory, address)
    address = byte(level.PIECES + 2 * piece) | byte(level.PIECES + 2 * piece + 1) << 8
    rows = []
    while byte(address) != 0xFF:
        count = byte(address)
        rows.append([byte(address + 1 + index) for index in range(count)])
        address += 1 + count
    return rows


def try_block(emulator, layout, piece, across):
    """Stand Pit on one block of a piece's top row; say what happened and give a picture."""
    emulator.load(layout)
    catch = [Piece(CATCH_ROW, 0, EIGHT_BLOCKS), Piece(CATCH_ROW, 8, EIGHT_BLOCKS)]
    under_test = Piece(UNDER_PIT[0], UNDER_PIT[1] - across, piece)
    level.install(emulator, [catch + [under_test], []], keep_exit=False)
    emulator.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES)
    shown = emulator.screen()
    emulator.step((), 60)
    rested = states.read(emulator)
    top, left = (UNDER_PIT[0] - 3) * BLOCK - HIDDEN, 0
    picture = shown[top:top + 5 * BLOCK, left:left + 6 * BLOCK].copy()
    if rested.status != states.PLAYING or altitude(rested) < STANDING - 2:
        return NOT_A_FLOOR, STANDING, altitude(rested), picture
    emulator.step(("DOWN",), 30)
    emulator.step((), 60)
    after = states.read(emulator)
    if after.status != states.PLAYING or altitude(after) < altitude(rested) - 2:
        return DROPS, altitude(rested), altitude(after), picture
    return HOLDS, altitude(rested), altitude(after), picture


def main():
    emulator = Emulator()
    level.to_layout(emulator)
    layout, memory = emulator.save(), emulator.memory()
    tiles = lambda block: tuple(states._byte(memory, MACROS + 4 * block + index) for index in range(4))
    pieces = {piece: piece_blocks(memory, piece) for piece in range(PIECES_IN_TABLE)}
    every_block = {block for rows in pieces.values() for row in rows for block in row}

    found, sheets = {}, {HOLDS: [], DROPS: [], NOT_A_FLOOR: []}   # block -> the answers it gave
    for piece, rows in pieces.items():
        for across, block in enumerate(rows[0][:UNDER_PIT[1] + 1]):
            if (piece, block) in {(tried_piece, tried_block) for tried_piece, tried_block, _ in found.get(block, [])}:
                continue
            answer, before, after, picture = try_block(emulator, layout, piece, across)
            found.setdefault(block, []).append((piece, block, answer))
            if not any(answer == earlier for _, _, earlier in found[block][:-1]):
                sheets[answer].append((block, piece, before, after, picture))

    for answer, tries in sheets.items():
        print(f"\n{answer.upper()}: {len(tries)} kinds of block")
        for block, piece, before, after, _ in tries:
            where = sorted(p for p, rows in pieces.items() if any(block in row for row in rows))
            print(f"  block {block:02x}  tiles {' '.join(f'{tile:02x}' for tile in tiles(block))}  tried in piece {piece:02x}"
                  f"  altitude {before} -> {after}  in pieces {' '.join(f'{p:02x}' for p in where)}")
        if tries:
            OUT.mkdir(parents=True, exist_ok=True)
            sheet = np.concatenate([picture for *_, picture in tries], axis=1).repeat(3, axis=0).repeat(3, axis=1)
            write_png(OUT / f"floors-{SHEET_NAMES[answer]}.png", sheet)

    mixed = {block: sorted({answer for _, _, answer in tries}) for block, tries in found.items() if len({a for _, _, a in tries}) > 1}
    print(f"\nBlocks that gave different answers in different pieces: {len(mixed)}")
    for block, answers in mixed.items():
        print(f"  block {block:02x}: " + "; ".join(f"piece {piece:02x} {answer}" for piece, _, answer in found[block]))
    untried = sorted(every_block - set(found))
    print(f"\nBlocks never tried, because they are not in the first three of any piece's top row: "
          f"{' '.join(f'{block:02x}' for block in untried) or 'none'}")
    print(f"\n{PIECES_IN_TABLE} pieces, {len(every_block)} kinds of block, {len(found)} tried. Pictures in {OUT.parent.name}/{OUT.name}/")


if __name__ == "__main__":
    main()
