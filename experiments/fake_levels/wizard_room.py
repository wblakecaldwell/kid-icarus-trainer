"""A gym room: a flat floor, one Eggplant Wizard, and a door on the right.

An experiment and a practice drill that alters the game (D-011, D-026, D-027).
Nothing here is a checked fact about the game until it is in the wiki. How it
was worked out is in experiments/log.md, run 43.

Eggplant Wizards live in the fortresses, so the room is built in the first
fortress. To get there: the game is started in its third stage with an exit
door written in beside Pit (level.py's way of changing a stage), and he walks
through it. The fortress keeps its rooms in the ROM, which is not touched, but
its list of where each room is kept is in the cartridge's memory. Every entry
of that list is pointed at a room of ours, written into memory beside it. The
game then adds the doors itself, at the sides, three rows above the bottom.

There are two rooms. "one" is a flat floor with one wizard. "four" has a
platform over the middle of the floor with two wizards on it, and two more on
the floor, one each side of the platform. The game's own code runs two wizards
in a room and no more, so "four" needs one more change to the game, set out
at begin_four() below.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.wizard_room FOLDER [four]

It builds the room, shows that standing still gets Pit turned into an eggplant,
finds by trial and error a way through the right-hand door without that, plays
it back twice to see it comes out the same, and saves the buttons in FOLDER.
Then, for two videos with the game's sound in `videos/` beside `repo/`:
    venv/bin/python -m experiments.fake_levels.wizard_room FOLDER [four] film
Trial and error from saved positions is a tool, never a result (D-003, D-006).
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.fake_levels import level
from experiments.fake_levels.level import Piece
from experiments.probes.common import write_png
from src import state as states
from src.emulator import Emulator

STAGE = 0x0130
THIRD_STAGE = 2
THIRD_STAGE_LIST_POINTER = 0x7BF4   # where the game keeps the place of the third stage's list of screens
EXIT_DOOR = 0x24                    # the piece that is a stage's exit door (log run 43)
FORTRESS_MARK = (0x7000, b"\x4c\x00\xa8")  # the first bytes of the fortress's layout, once it is in memory
ROOM_LIST, ROOMS = 0x7027, 42       # the fortress's list of where each kind of room is kept
OUR_ROOM = 0x7300                   # where ours is written: over the other fortresses' layout, unused in this one
ENEMY_TABLE = (0x7130, 0x716D)      # one byte for each place on the fortress's map: which enemies are in the room there
EGGPLANT_WIZARDS = 0x60             # that byte for two Eggplant Wizards
STATUS, X, Y, HEALTH = 0x0721, 0x0723, 0x0720, 0x00A6
IN_PLAY = 0x81                      # Pit's status while he is playing in a fortress (128 in the stages)
CURSED = 0x006F                     # 0 as himself, 1 once an eggplant has hit him and he is one
ENEMY_SLOTS = (0x0760, 0x0780)      # the two enemies of a room: 32 bytes each, down the screen first, across at +3
EMPTY_SLOT = bytes([0xF8, 0, 0, 0] * 8)
WIZARD_ACROSS = 0x88                # where the one wizard is put: the middle of the room

# Pieces of the fortress, by number: 5 is four bricks in a row, 4 a column of five bricks,
# 9 a pillar, 1 seven floor tiles in a row. The floor is at the level of the doors.
ROOM = ([(0, column, 5, 1) for column in (0, 4, 8, 12)]
        + [(1, 0, 9, 0), (1, 15, 9, 0), (2, 0, 4, 1), (2, 15, 4, 1), (4, 0, 4, 1), (4, 15, 4, 1)]
        + [(8, 1, 1, 0), (8, 8, 1, 0)]
        + [(row, column, 5, 1) for row in (9, 10, 11) for column in (0, 4, 8, 12)])


def room_bytes(pieces, colour=1):
    out = [colour]
    for row, column, piece, colours in pieces:
        out += [row << 4 | column, piece, colours]
    return bytes(out + [0xFD, 0xFF])


def byte(emulator, address):
    return states._byte(emulator.memory(), address)


def into_fortress(emulator, room, enemies, also=lambda: None):
    """From power-on to the first frame Pit can move in a fortress room of ours.

    enemies: the byte put in every place of the enemy table. also: called each
    time the room is written, for anything else that must be in memory by then.
    """
    if emulator.frame:
        raise ValueError("the game must be at power-on")
    for buttons, frames in (((), 400), (("START",), 4), ((), 60)):
        emulator.step(buttons, frames)
    emulator._data.memory.assign(STAGE, "|u1", THIRD_STAGE)
    emulator.step(("START",), 4)
    for _ in range(level.LAYOUT_ARRIVES - 468):
        emulator.step((), 1)
        emulator._data.memory.assign(STAGE, "|u1", THIRD_STAGE)
    floor = [Piece(11, 0, level.EIGHT_BLOCKS), Piece(11, 8, level.EIGHT_BLOCKS)]
    level.install(emulator, [floor + [Piece(9, 6, EXIT_DOOR, 0)], []], keep_exit=False)
    level._poke(emulator, THIRD_STAGE_LIST_POINTER, level.STAGE_LIST.to_bytes(2, "little"))
    emulator.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES)
    # Walk through the exit door. The fortress's layout arrives over three frames and the first
    # room is drawn straight after, so ours is written on each of them.
    written = 0
    for _ in range(900):
        emulator.step(("RIGHT",) if not written else (), 1)
        address, mark = FORTRESS_MARK
        if written < 6 and bytes(byte(emulator, address + index) for index in range(len(mark))) == mark:
            level._poke(emulator, OUR_ROOM, room_bytes(room))
            level._poke(emulator, ROOM_LIST, OUR_ROOM.to_bytes(2, "little") * ROOMS)
            first, last = ENEMY_TABLE
            level._poke(emulator, first, [enemies] * (last - first))
            also()
            written += 1
        if written and byte(emulator, STATUS) == IN_PLAY and emulator.screen().any():
            return
    raise RuntimeError("the fortress did not begin")


def begin(emulator, wizard=True):
    """The room with one wizard: from power-on to the moment Pit can move in it."""
    into_fortress(emulator, ROOM, EGGPLANT_WIZARDS if wizard else 0)
    if wizard:
        # The enemies come into the room a moment after Pit can move. Wait for them, then take
        # one out: the game puts two wizards in, one of them inside the floor. The other is
        # stood in the middle of the room.
        one, two = ENEMY_SLOTS
        for _ in range(300):
            if byte(emulator, one) != EMPTY_SLOT[0] and byte(emulator, two) != EMPTY_SLOT[0]:
                break  # both have a place on the screen: they are in the room
            emulator.step((), 1)
        else:
            raise RuntimeError("the wizards did not come")
        level._poke(emulator, two, EMPTY_SLOT)
        level._poke(emulator, one + 3, [WIZARD_ACROSS])
    # The enemy table is left as it is: cleared, the wizard in this room stops moving (tried, log
    # run 43). So the room through the door has wizards too; the level ends at the door.


# Four-wizard room placed at the lowest row so thrown eggplants despawn sooner and re-throw faster.
# The floor is the bottom row. The game puts the doors three rows above that whatever
# we do, so each door has a short ledge at its foot, as the game's own rooms have. The platform is
# bricks in row 7, columns 5 to 10, with three rows clear between it and the floor.
ROOM_FOUR = ([(0, column, 5, 1) for column in (0, 4, 8, 12)]
             + [(1, 0, 9, 0), (1, 15, 9, 0), (2, 0, 4, 1), (2, 15, 4, 1), (7, 0, 4, 1), (7, 15, 4, 1)]
             + [(7, 5, 5, 1), (7, 7, 5, 1)]            # the platform
             + [(8, 1, 7, 1), (8, 13, 7, 1)]           # a ledge at the foot of each door
             + [(11, 1, 1, 0), (11, 8, 1, 0)])         # the floor
BOSS_ROOM = 0xF0                    # the enemy-table byte for the boss's room
BOSS_HOOK = 0x7003                  # in a boss's room the game jumps here, in the cartridge's memory, once a frame
OUR_CODE = 0x7F80                   # a stretch of that memory the game leaves empty, where our few instructions go
WIZARD_ROUTINE, EGGPLANT_ROUTINE = 0x8755, 0x87CB  # the game's own routines for one wizard and for one eggplant
WIZARD_KIND = 0x68                  # an enemy's second byte for a wizard that has yet to be set up
PLACES_TABLE = 0x71B3               # where the game looks up each enemy's starting row and column
# Where each of the four is kept in memory, and where it begins: row in the high half, column in the low.
# The places in memory are chosen to keep clear of Pit, his arrows, the pictures of the status line,
# and three bytes the boss's room looks at every frame (0x0771, 0x0781, 0x0791).
FOUR = {0x50: 0x56, 0x84: 0x59, 0xA4: 0x93, 0xC4: 0x9C}


def begin_four(emulator):
    """The room with four wizards: from power-on to the moment Pit can move in it.

    The game's code for wizards deals with two a room. To have four, the room is
    marked as the boss's room, where the game, once a frame, jumps to a spot in
    the cartridge's memory. That spot is pointed at eleven instructions of ours,
    written into memory: for each of four wizards, call the game's own routine
    for his eggplant and then the game's own routine for him. No boss appears,
    because what would have made one is what was replaced. Every wizard and
    every eggplant is still run by the game's code, unchanged; what is ours is
    how many times it is called. The ROM is not touched.
    """
    code = []
    for slot in FOUR:
        code += [0xA2, slot + 0x18, 0x20, EGGPLANT_ROUTINE & 0xFF, EGGPLANT_ROUTINE >> 8,   # LDX #eggplant; JSR
                 0xA2, slot, 0x20, WIZARD_ROUTINE & 0xFF, WIZARD_ROUTINE >> 8]              # LDX #wizard; JSR
    code.append(0x60)                                                                       # RTS

    def also():
        level._poke(emulator, OUR_CODE, code)
        level._poke(emulator, BOSS_HOOK, [0x4C, OUR_CODE & 0xFF, OUR_CODE >> 8])            # JMP to ours
        for slot, place in FOUR.items():
            level._poke(emulator, PLACES_TABLE + (((slot - 0x60) & 0xFF) >> 5), [place])

    into_fortress(emulator, ROOM_FOUR, BOSS_ROOM, also)
    for slot in FOUR:
        level._poke(emulator, 0x0700 + slot, EMPTY_SLOT)
        level._poke(emulator, 0x0700 + slot + 1, [WIZARD_KIND])


def reading(emulator):
    memory = emulator.memory()
    return {name: states._byte(memory, address)
            for name, address in (("x", X), ("y", Y), ("status", STATUS), ("health", HEALTH), ("cursed", CURSED))}


CHOICES = [("RIGHT",), ("RIGHT", "A"), ("RIGHT", "B"), ("LEFT",), ("LEFT", "A"), ("A",), ("B",), ()]


def find_a_way(emulator, start, seed=0, tries=40000):
    """Trial and error from saved positions: through the right-hand door, never cursed. Returns the buttons, frame by frame."""
    random = np.random.default_rng(seed)
    cells = {}  # (how far across, how far down, coarsely) -> (snapshot, buttons so far)

    def note(snapshot, pressed):
        now = reading(emulator)
        key = (now["x"] // 8, now["y"] // 16)
        if key not in cells or len(pressed) < len(cells[key][1]):
            cells[key] = (snapshot, pressed)

    note(start, [])
    for attempt in range(tries):
        keys = list(cells)
        weights = np.array([1.0 + key[0] for key in keys]) ** 2  # prefer places further right
        snapshot, pressed = cells[keys[random.choice(len(keys), p=weights / weights.sum())]]
        emulator.load(snapshot)
        pressed = list(pressed)
        before = reading(emulator)
        for _ in range(int(random.integers(1, 6))):
            buttons = CHOICES[int(random.choice(len(CHOICES), p=(0.3, 0.25, 0.1, 0.05, 0.05, 0.05, 0.1, 0.1)))]
            for _ in range(int(random.integers(4, 25))):
                emulator.step(buttons, 1)
                pressed.append(buttons)
                now = reading(emulator)
                if now["cursed"] or now["status"] != IN_PLAY and now["x"] > 100 or now["health"] < before["health"]:
                    break  # cursed, dead or hurt: thrown away
                if before["x"] >= 216 and now["x"] <= 40:
                    return pressed, attempt + 1  # through the door: he is at the left of the next room
                before = now
            else:
                continue
            break
        else:
            note(emulator.save(), pressed)
    return None, tries


def replay(pressed, build=begin, folder=None, name="run"):
    """Build the room afresh and press the buttons; say how it ended."""
    emulator = Emulator()
    build(emulator)
    start = reading(emulator)
    if folder:
        write_png(folder / f"{name}-start.png", emulator.screen())
    ever_cursed, through, last = False, False, start
    for buttons in pressed:
        emulator.step(tuple(buttons), 1)
        now = reading(emulator)
        ever_cursed |= bool(now["cursed"])
        through |= last["x"] >= 216 and now["x"] <= 40
        last = now
    if folder:
        write_png(folder / f"{name}-end.png", emulator.screen())
    result = {"cursed": ever_cursed, "through_the_right_door": through,
              "health": (start["health"], last["health"]), "fingerprint": emulator.fingerprint()}
    emulator.close()
    return result


def film(folder, build, name):
    from experiments.fake_levels.film import VIDEOS, record
    saved = json.loads((folder / "pressed.json").read_text())
    for kind, pressed in (("way-through", saved["pressed"] + [[]] * 90), ("standing-still", [[]] * saved["standing_still"])):
        emulator = Emulator()
        build(emulator)
        record(emulator, pressed, VIDEOS / f"{name}-{kind}.mp4")
        emulator.close()


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    four = "four" in sys.argv[2:]
    build, name = (begin_four, "gym-four-wizards-room") if four else (begin, "gym-wizard-room")
    if "film" in sys.argv[2:]:
        return film(folder, build, name)
    still = replay([()] * 400, build, folder=folder, name="standing-still")
    print("standing still for 400 frames:", {key: still[key] for key in ("cursed", "through_the_right_door", "health")})
    walking = replay([("RIGHT",)] * 400, build)
    print("walking right for 400 frames: ", {key: walking[key] for key in ("cursed", "through_the_right_door", "health")})
    emulator = Emulator()
    build(emulator)
    pressed, attempts = find_a_way(emulator, emulator.save())
    emulator.close()
    if pressed is None:
        print(f"no way through found in {attempts} tries")
        sys.exit(1)
    print(f"a way through found on try {attempts}: {len(pressed)} frames")
    first = replay(pressed, build, folder=folder, name="way-through")
    second = replay(pressed, build)
    print("played back:      ", {key: first[key] for key in ("cursed", "through_the_right_door", "health")})
    print("played back again:", "the same, to the last byte" if second == first else "DIFFERENT")
    (folder / "pressed.json").write_text(json.dumps({"pressed": pressed, "standing_still": 400}))
    unhurt = first["health"][1] >= first["health"][0]  # no damage at all on the way (D-028)
    print("the way through takes no damage:", unhurt)
    ok = first["through_the_right_door"] and not first["cursed"] and unhurt and second == first and still["cursed"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
