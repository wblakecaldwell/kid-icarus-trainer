"""The nose room, made up: stage 1's side room 34, with its ledges moved, for the gym's battles (log run 117).

Procedural side-room combat drill: randomizes room 34 platform layouts and keeps
the exit door closed until all 8 noses are defeated.

What was found (log run 117), all on the first world as the game copies it into the cartridge's memory:

- Stage 1's door on its screen 6 (counted from the bottom, row 9 column 3) leads to room 34, the room with eight
  small blue fliers (the "noses", kinds 105 and 106; 107 while one is dying). The doors are a list in the ROM,
  four bytes each (stage, screen, where, room); memory holds where the list is, at level.DOORS (log run 50).
  A list of our own, one door to room 34 at row 9 column 1 of a made-up level's first screen, sends Pit into the
  room when he walks left from the level's start.
- The room's layout is kept in memory from LAYOUT (0x77C5) to 0x780F, in the format of a stage's screen (a colour
  byte, three bytes a piece, then 0xFD 0xFF). Blanking it blanked the room; the two layouts after it did not
  change it. Written over before he goes in, ours is drawn.
- In the room his height reads 240; back in the stage it reads the stage's. He leaves by standing in front of
  the door (x 215, on the brick base under it) for about a second. Kept at x 212 or less there, he cannot.
- With all eight noses dead no more come (100 seconds watched). A nose hit by enough arrows turns to kind 107
  and its slot empties a moment later.

A made-up room keeps the room's walls, ceiling, floor, door and the brick base under the door, and puts 3 to 6
ledges of the room's own kinds at places chosen with the attempt's random numbers.
"""

LAYOUT, LAYOUT_END = 0x77C5, 0x7810   # room 34's layout: LAYOUT_END is one past its 0xFF
ROOM = 34
DOOR_LIST = 0x77BF                    # five bytes of ours, just below the side rooms: one door, then 0xFF
DOOR_WHERE = 0x91                     # row 9, column 1 of the made-up level's first screen
NOSES = (105, 106, 107)               # 107: a nose that has been hit and is dying
NOSE_SLOTS = range(0x760, 0x7D8, 0x10)
DOOR_SPOT_X, HELD_AT_X, BASE_Y = 215, 212, 140   # he leaves from x 215 on the base (y 154); kept at 212 while closed
HEIGHT_IN_ROOM = 240

# The room's own pieces that are not ledges: ceiling, walls, the door, the brick base under it, the floor.
FRAME = ([(0x00, 0x21, 1), (0x04, 0x21, 1), (0x08, 0x21, 1), (0x0C, 0x21, 1)]
         + [(where, 0x20, 1) for where in (0x20, 0x2F, 0x60, 0x6F, 0xA0, 0xAF, 0x7E, 0xBE)]
         + [(0x8E, 0x11, 0), (0xAB, 0x03, 3)]
         + [(0xD0, 0x21, 1), (0xD4, 0x21, 1), (0xD8, 0x21, 1), (0xDC, 0x21, 1)])
# The room's own ledges: piece, width in blocks, colours.
LEDGES = ((0x0E, 2, 1), (0x0A, 3, 1), (0x06, 1, 3))
LEDGE_ROWS = range(3, 12)             # rows from the top; the ceiling is rows 0 and 1, the floor 13 and 14
KEEP_CLEAR = {(row, column) for row in range(7, 11) for column in range(10, 15)}   # round the door and where he comes in
ORIGINAL = bytes.fromhex("010021010421010821010c21012020012f2001410603"
                         "4d0e01602001 6f2001710e017c0a017e20018e1100a02001a10a01a70e01ab0303af2001be2001"
                         "d02101d42101d82101dc2101fdff".replace(" ", ""))


def made_up(random):
    """Bytes for a room: the frame, and 3 to 6 ledges placed with `random` (a numpy Generator)."""
    pieces, taken = list(FRAME), set(KEEP_CLEAR)
    wanted = int(random.integers(3, 7))
    for _ in range(200):
        if len(pieces) - len(FRAME) == wanted:
            break
        piece, width, colours = LEDGES[int(random.integers(len(LEDGES)))]
        row, column = int(random.choice(LEDGE_ROWS)), int(random.integers(1, 15 - width))
        cells = {(row, column + across) for across in range(width)}
        near = {(r, c) for r, c in cells for r in (row - 1, row, row + 1)}   # a row clear above and below each ledge
        if near & taken:
            continue
        taken |= cells | near
        pieces.append((row << 4 | column, piece, colours))
    return room_bytes(pieces)


def room_bytes(pieces):
    out = bytes([1] + [byte for piece in pieces for byte in piece] + [0xFD, 0xFF])
    if len(out) > LAYOUT_END - LAYOUT:
        raise ValueError(f"the room needs {len(out)} bytes and there are {LAYOUT_END - LAYOUT}")
    return out


def blocks(emulator, layout, door_open):
    """The room as the map shows it: 15 rows by 16 columns of kinds, bottom row first, as stage_blocks gives them.
    While the door is closed it is rendered as solid (a wall)."""
    import numpy as np
    from experiments.fake_levels import level as levels
    from experiments.train_screen import block_map
    cells = np.zeros((levels.ROWS, levels.COLUMNS), np.uint8)
    rows_of = {}
    position = 1
    while layout[position] != 0xFD:
        where, piece = layout[position], layout[position + 1]
        if piece not in rows_of:
            address = levels._peek(emulator, levels.PIECES + 2 * piece, 2)
            address = address[0] | address[1] << 8
            rows = []
            while levels._peek(emulator, address, 1)[0] != 0xFF:
                count = levels._peek(emulator, address, 1)[0]
                rows.append(list(levels._peek(emulator, address + 1, count)))
                address += 1 + count
            rows_of[piece] = rows
        for down, row in enumerate(rows_of[piece]):
            for across, block in enumerate(row):
                if (where >> 4) + down < levels.ROWS and (where & 15) + across < levels.COLUMNS:
                    kind = block_map.kind_of(block)
                    if kind == block_map.DOOR and not door_open:
                        kind = block_map.SOLID
                    cells[(where >> 4) + down, (where & 15) + across] = kind
        position += 3
    return cells[::-1]
