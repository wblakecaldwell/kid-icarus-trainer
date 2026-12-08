"""Does a block stop Pit from the side, or from below? For the gym's walls.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_walls

Probes which first-world terrain pieces act as horizontal walls or overhead ceilings
for walled gym level generation. Stage 1 wraps round from one side to the other, so a level
that makes him walk all the way across needs walls; log run 49 tried floors
only.

Each of the first world's 42 pieces is tried in turn, on an otherwise empty
screen with a wide pink floor under Pit:

- a wall: the piece is written three times (fewer if it is tall), one above the other, with its
  left end 4 columns to Pit's right, its lowest copy standing on the floor.
  Right is held for 2 seconds. If he ends left of the piece, it stopped him.
- a ceiling: the piece is written with its lowest row 3 rows above the floor
  under Pit, over him. Jump is held for a second. If he gets less high than
  with no ceiling, it stopped him.

Each answer is compared with the same try on an empty screen, which is also
printed: what "not stopped" looks like. No seed; nothing in it is random.
Nothing is judged and no rule relies on it (a finding, not a fact).
"""

from experiments.fake_levels import level
from experiments.fake_levels.level import EIGHT_BLOCKS, Piece
from experiments.probes.probe_floors import PIECES_IN_TABLE, altitude, piece_blocks
from src import state as states
from src.emulator import Emulator

FLOOR_ROW, PIT_COLUMN = 11, 2       # the block under Pit when a stage begins (row from the top, column)
WALL_COLUMN = PIT_COLUMN + 4        # the wall's left end
BLOCK = 16


def tried(emulator, layout, pieces, buttons, frames):
    """Pit on the floor with these pieces round him; the buttons held. Gives his furthest x and his highest altitude."""
    emulator.load(layout)
    floor = [Piece(FLOOR_ROW, 0, EIGHT_BLOCKS), Piece(FLOOR_ROW, 8, EIGHT_BLOCKS)]
    level.install(emulator, [floor + pieces, []], keep_exit=False)
    emulator.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES + 30)
    start = states.read(emulator)
    furthest, highest = start.x, altitude(start)
    for _ in range(frames):
        emulator.step(buttons, 1)
        reading = states.read(emulator)
        furthest, highest = max(furthest, reading.x), max(highest, altitude(reading))
    return start.x, furthest, altitude(start), highest


def main():
    emulator = Emulator()
    level.to_layout(emulator)
    layout, memory = emulator.save(), emulator.memory()
    shapes = {piece: piece_blocks(memory, piece) for piece in range(PIECES_IN_TABLE)}

    start_x, open_x, _, _ = tried(emulator, layout, [], ("RIGHT",), 120)
    _, _, ground, open_high = tried(emulator, layout, [], ("A",), 60)
    print(f"empty screen: walking right for 2 seconds takes him from x {start_x} to {open_x}; "
          f"a held jump takes him from altitude {ground} to {open_high}")
    wall_x = WALL_COLUMN * BLOCK
    print(f"the wall's left edge is at x {wall_x}; a ceiling's underside is {3 * BLOCK} pixels above the floor\n")

    stops, ceilings = [], []
    for piece, rows in shapes.items():
        height = len(rows)
        copies = min(3, FLOOR_ROW // height)   # a tall piece is stacked fewer times, so that it stays on the screen
        if not copies or FLOOR_ROW - 3 - height + 1 < 0:
            print(f"piece {piece:02x} ({height} high): too tall to try here")
            continue
        wall = [Piece(FLOOR_ROW - height * (copy + 1), WALL_COLUMN, piece) for copy in range(copies)]
        _, furthest, _, _ = tried(emulator, layout, wall, ("RIGHT",), 120)
        roof = [Piece(FLOOR_ROW - 3 - height + 1, 0, piece), Piece(FLOOR_ROW - 3 - height + 1, PIT_COLUMN, piece)]
        _, _, _, highest = tried(emulator, layout, roof, ("A",), 60)
        blocks = " ".join(f"{block:02x}" for block in rows[0])
        side = "STOPS him" if furthest < wall_x else "lets him through"
        above = "STOPS his jump" if highest < open_high - 4 else "does not stop his jump"
        print(f"piece {piece:02x} ({len(rows[0])} wide, {height} high; top row {blocks}): as a wall {side} (x {furthest}); "
              f"as a ceiling {above} (altitude {highest})")
        stops.append(furthest < wall_x)
        ceilings.append(highest < open_high - 4)
    print(f"\n{sum(stops)} of {len(stops)} pieces stop him from the side; {sum(ceilings)} of {len(ceilings)} stop his jump from below")


if __name__ == "__main__":
    main()
