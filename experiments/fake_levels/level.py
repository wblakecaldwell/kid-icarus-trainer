"""Made-up levels: writes our own layout over stage 1's before the game draws it.

An experiment, and a practice drill that alters the game (D-011). Nothing here
is a checked fact about the game until it is written up in the wiki. The ROM is
not touched: the game copies its first world's layout into the cartridge's own
memory when play begins, and reads it from there, so the layout can be changed
in memory. How this was found is in experiments/log.md, run 41.

What the layout looks like in memory, as far as it has been worked out:

- A stage is a list of screens, bottom first. Stage 1's list is at STAGE_LIST.
- A screen is one colour byte, then three bytes for each piece (where it goes,
  which piece, which colours), then 0xFD 0xFF. A screen is 16 blocks wide and
  15 tall; a block is 16 pixels. "Where" is the row in the high half of the
  byte and the column in the low half, row 0 at the top.
- A piece is a small arrangement of blocks, kept in a table of its own that
  this code reads and never changes.
- Four tables with one byte for each screen say which enemies and doors appear
  there. With two of them at 0, enemies and a door still came higher up (log
  run 41); with all four at 0 a full climb was not hit once (log run 48).
- The doors to side rooms are not in those tables. They are in a list in the
  ROM: four bytes for each door (stage, screen, where, which room), ended by
  0xFF. Memory holds only where that list is, at DOORS. Stage 1 has doors on
  its screens 1, 6 and 7, counted from the bottom, whatever we draw there (log
  run 50). Pointing DOORS at an 0xFF of our own leaves the stage with none.
"""

from dataclasses import dataclass

from src import state as states

STAGE_LIST = 0x7C1A       # stage 1's list of screens: two bytes each, bottom first, then 0xFFFF
STAGE_LIST_ROOM = 12      # how many screens stage 1's list has room for before stage 2's list begins
SCREENS = 0x7000          # where screens are kept; ours are written from here
SCREENS_END = 0x77C5      # the side rooms begin here and are left alone
TOP_SCREEN = 0x7000       # the game's own last screen of stage 1, with the exit door
TOP_SCREEN_END = 0x7039
BELOW_TOP = 0x72D3        # the game's own screen under that one: the way into the top screen starts here
BELOW_TOP_END = 0x7309
WAY_IN = (12, 6)          # row and column of the left end of the wide platform at the bottom of that screen
OWN_SCREENS = 2           # how many of the game's own screens are kept at the top
PIECES = 0x7C7C           # the table of pieces: two bytes each, pointing at the piece
ENEMY_TABLES = (0x7CD6, 0x7D0B, 0x7D40, 0x7D75)  # stage 1's enemies, doors and what they hold: four tables, one byte in each for each screen
DOORS = 0x7F56            # two bytes: where the list of doors to side rooms is
LAYOUT_ARRIVES = 473      # frames from power-on, with the button presses in begin(), at which the layout is in memory and not yet drawn
PLAY_BEGINS = 788         # frames from power-on at which the player has control
COLUMNS, ROWS, BLOCK = 16, 15, 16

# Pieces, by their number in the game's table. Only the ones used here are named.
ONE_BLOCK = 0x06          # one block of pink brick; stood on in log run 41
FOUR_BLOCKS = 0x03        # four of them in a row
EIGHT_BLOCKS = 0x0B       # eight in a row
BRICK_COLOURS = 3


@dataclass(frozen=True)
class Piece:
    row: int
    column: int
    piece: int = ONE_BLOCK
    colours: int = BRICK_COLOURS


def screen_bytes(pieces, colour=1):
    """One screen as the game keeps it."""
    out = [colour]
    for piece in sorted(pieces, key=lambda piece: (piece.row, piece.column)):
        if not (0 <= piece.row < ROWS and 0 <= piece.column < COLUMNS):
            raise ValueError(f"{piece} is off the screen")
        out += [piece.row << 4 | piece.column, piece.piece, piece.colours]
    return bytes(out + [0xFD, 0xFF])


def _poke(emulator, address, data):
    for offset, value in enumerate(data):
        emulator._data.memory.assign(address + offset, "|u1", int(value))


def _peek(emulator, address, count):
    memory = emulator.memory()
    return bytes(states._byte(memory, address + offset) for offset in range(count))


def to_layout(emulator):
    """From power-on to the frame at which the layout is in memory and nothing is drawn yet."""
    if emulator.frame:
        raise ValueError("the game must be at power-on")
    for buttons, frames in (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), LAYOUT_ARRIVES - 468)):
        emulator.step(buttons, frames)


def install(emulator, screens, enemies=False, keep_exit=True, below_exit=()):
    """Write our screens over stage 1. Call at the frame to_layout() leaves the game at.

    screens: a list, bottom first, each a list of Piece. With keep_exit the
    game's own top two screens are put above them, so the level ends at the real
    exit door; below_exit is any pieces of ours to add to the lower of those two.
    With enemies false there are none, and no doors to side rooms; with it true
    each screen keeps the enemies and doors the game's own stage 1 has at that
    height.
    """
    count = len(screens) + (OWN_SCREENS if keep_exit else 0)
    if count > STAGE_LIST_ROOM:
        raise ValueError(f"{count} screens, and stage 1's list has room for {STAGE_LIST_ROOM}")
    top = _peek(emulator, TOP_SCREEN, TOP_SCREEN_END - TOP_SCREEN)
    below = _peek(emulator, BELOW_TOP, BELOW_TOP_END - BELOW_TOP)
    if top[-2:] != b"\xfd\xff" or below[-2:] != b"\xfd\xff":
        raise ValueError("the layout is not in memory, or is not the one this code knows")
    below = below[:-2] + screen_bytes(below_exit)[1:]
    blob, pointers = bytearray(top), []
    for data in [screen_bytes(pieces) for pieces in screens] + ([below] if keep_exit else []):
        pointers.append(SCREENS + len(blob))
        blob += data
    if SCREENS + len(blob) > SCREENS_END:
        raise ValueError(f"the screens need {len(blob)} bytes and there are {SCREENS_END - SCREENS}")
    if keep_exit:
        pointers.append(TOP_SCREEN)
    _poke(emulator, SCREENS, blob)
    listed = b"".join(pointer.to_bytes(2, "little") for pointer in pointers) + b"\xff\xff"
    _poke(emulator, STAGE_LIST, listed)
    if not enemies:
        for table in ENEMY_TABLES:
            _poke(emulator, table, [0] * STAGE_LIST_ROOM)
        end_of_list = STAGE_LIST + len(listed) - 2   # the 0xFF that ends our list of screens ends a list of doors as well
        _poke(emulator, DOORS, end_of_list.to_bytes(2, "little"))


def begin(emulator, screens, **options):
    """From power-on: put our screens in and run on until the player has control."""
    to_layout(emulator)
    install(emulator, screens, **options)
    emulator.step((), PLAY_BEGINS - LAYOUT_ARRIVES)


# World 3 (Skyworld, area 0x00A0=6) Cart RAM layout constants (indexed in docs/full_game_rom_index.md).
W3_STAGE_LIST = 0x7755
W3_STAGE_LIST_ROOM = 12
W3_SCREENS = 0x7000
W3_SCREENS_END = 0x76F0
W3_ENEMY_TABLES = (0x77E7, 0x7821, 0x785B, 0x7895)
W3_WORLD_SCREENS = 41
W3_LAYOUT_ARRIVES = 472
W3_LEAD_IN = 60


def to_layout_w3(emulator):
    """From power-on to the frame at which World 3 (Skyworld) Cart RAM layout is loaded and not yet drawn."""
    if emulator.frame:
        raise ValueError("the game must be at power-on")
    for buttons, frames in (((), 400), (("START",), 4), ((), 60)):
        emulator.step(buttons, frames)
    emulator._data.memory.assign(0x00A0, "|u1", 6)
    emulator._data.memory.assign(0x0130, "|u1", 0)
    emulator.step(("START",), 4)
    for _ in range(4):
        emulator.step((), 1)
        emulator._data.memory.assign(0x00A0, "|u1", 6)
        emulator._data.memory.assign(0x0130, "|u1", 0)


def install_w3(emulator, screens, enemies=False):
    """Write procedural gym screens over World 3 (3-1) in Cart RAM at W3_LAYOUT_ARRIVES."""
    if len(screens) > W3_STAGE_LIST_ROOM:
        raise ValueError(f"{len(screens)} screens exceeds World 3 list room {W3_STAGE_LIST_ROOM}")
    blob, pointers = bytearray(), []
    for pieces in screens:
        pointers.append(W3_SCREENS + len(blob))
        blob += screen_bytes(pieces, colour=2)
    if W3_SCREENS + len(blob) > W3_SCREENS_END:
        raise ValueError(f"World 3 screens need {len(blob)} bytes, max {W3_SCREENS_END - W3_SCREENS}")
    _poke(emulator, W3_SCREENS, blob)
    listed = b"".join(pointer.to_bytes(2, "little") for pointer in pointers) + b"\xff\xff"
    _poke(emulator, W3_STAGE_LIST, listed)
    if not enemies:
        for table in W3_ENEMY_TABLES:
            _poke(emulator, table, [0] * W3_STAGE_LIST_ROOM)
        end_of_list = W3_STAGE_LIST + len(listed) - 2
        _poke(emulator, DOORS, end_of_list.to_bytes(2, "little"))
