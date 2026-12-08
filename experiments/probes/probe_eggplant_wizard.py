"""Checks, in the running game, the Eggplant Wizard's rules as read from the game's code.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_eggplant_wizard

The rules were read by taking apart the game's code for the wizard (the ROM,
where it sits outside the repository; experiments/log.md run 44). This script
does not read the ROM. It builds the gym's wizard room, lets the game run, and
compares what the game's memory does on every frame with what the rules say it
should do. No seed: every input is fixed.

The rules, as read:

- A wizard owns one eggplant. Whenever that eggplant is not in flight and the
  wizard is up and walking, it is thrown on that very frame. So he throws
  again the moment the last one is gone.
- It starts at the wizard's place, 16 pixels up, moving 1 pixel a frame towards
  the side Pit is on at that moment, and never changes sideways.
- Its upward speed starts at one of two values, 0x80 (a high throw) or 0xA0 (a
  low one), by one bit of the game's random number (read in the code; which
  bit it took on a given throw is not checked here). Each frame the value goes
  up by 2; past 0xF8 it becomes 0x08 and it starts to fall, speeding up to
  0x78. The top four bits pick how far it moves that frame (SPEEDS below).
- It is gone when it is 0xF0 or more down the screen, or 0xF8 or more across,
  or when it hits Pit. Floors and walls do not stop it.
- A hit turns Pit into an eggplant (0x006F becomes 1) unless he is flashing
  from an earlier hit (0x0728 not 0).
- The wizard walks 1 pixel every 4 frames and turns round at a wall, at the
  end of a floor, and near the screen's edges. He takes no notice of Pit.
"""

import numpy as np

from experiments.fake_levels import level
from experiments.fake_levels.wizard_room import CURSED, ENEMY_SLOTS, begin
from src import state as states
from src.emulator import Emulator

FRAME_COUNT, RANDOM, PIT_X, PIT_FLASHING = 0x0014, 0x0026, 0x0723, 0x0728
EGGPLANT = ENEMY_SLOTS[0] + 0x18  # the eggplant's part of the first enemy's 32 bytes
GONE = 0xF8


def moved(speed, frame_count):
    """Pixels moved in one frame for a speed byte, as the game's code does it."""
    if (speed & 0xFC) < 0x04 or (speed & 0xFC) >= 0xFC:
        return 0
    every = lambda mask, step: step if frame_count & mask == 0 else 0
    return [every(15, 1), every(7, 1), every(3, 1), every(1, 1), 1, 2, 3, 4,
            -4, -3, -2, -1, every(1, -1), every(3, -1), every(7, -1), every(15, -1)][speed >> 4]


def next_rise(value):
    """The eggplant's up-and-down value on the next frame."""
    if value >= 0x80:
        return 0x08 if value + 2 >= 0xF8 else value + 2
    return value if value == 0 or value >= 0x78 else value + 2


def watch(emulator, frames, each_frame=lambda: None):
    """Run the game, and return memory before and after each frame the eggplant was in flight throughout."""
    rows = []
    for _ in range(frames):
        each_frame()
        before = emulator.memory()
        emulator.step((), 1)
        rows.append((before, emulator.memory()))
    return rows


def b(memory, address):
    return states._byte(memory, address)


def main():
    emulator = Emulator()
    begin(emulator)
    start = emulator.save()

    def keep_pit_safe():
        level._poke(emulator, PIT_FLASHING, [0x7F])  # flashing: nothing can hit him, so every eggplant flies its whole path

    rows = watch(emulator, 3000, keep_pit_safe)
    flights, agree, checked, throws, sides, kinds = [], 0, 0, [], [], []
    for frame, (before, after) in enumerate(rows):
        y0, y1 = b(before, EGGPLANT), b(after, EGGPLANT)
        if y0 == GONE and y1 != GONE:
            throws.append(frame)
            wizard_x, wizard_y = b(after, ENEMY_SLOTS[0] + 3), b(after, ENEMY_SLOTS[0])
            sides.append((b(after, EGGPLANT + 4), b(before, PIT_X) >= b(after, EGGPLANT + 3)))
            kinds.append((b(after, EGGPLANT + 6), bool(b(before, RANDOM) & 0x40)))
            flights.append({"from": (b(after, EGGPLANT + 3), y1), "wizard": (wizard_x, wizard_y), "start": b(after, EGGPLANT + 6),
                            "top": y1, "frames": 0})
        elif y0 != GONE and flights:
            flight = flights[-1]
            flight["frames"] += 1
            flight["top"] = min(flight["top"], y0)
            if y1 != GONE:
                checked += 1
                rise = next_rise(b(before, EGGPLANT + 6))
                count = b(before, FRAME_COUNT)  # the game's count of frames as the frame begins
                right = (b(before, EGGPLANT + 3) + moved(b(before, EGGPLANT + 4), count)) & 0xFF
                down = (y0 + moved(rise & 0xF0, count)) & 0xFF
                agree += (b(after, EGGPLANT + 6), b(after, EGGPLANT + 3), y1) == (rise, right, down)
            else:
                flight["ended at"] = (b(before, EGGPLANT + 3), y0)
    gaps = np.diff(throws)
    whole = [flight for flight in flights if "ended at" in flight]
    print(f"Pit kept from harm, standing at the left door, for {len(rows)} frames ({len(rows) / 60:.0f} seconds):")
    print(f"  eggplants thrown: {len(throws)}; frames from one throw to the next: {sorted(set(gaps.tolist()))}")
    print(f"  frames in flight, high throws: {sorted({f['frames'] for f in whole if f['start'] < 0xA0})}; "
          f"low throws: {sorted({f['frames'] for f in whole if f['start'] >= 0xA0})}")
    print(f"  frames between an eggplant going and the next being thrown: "
          f"{sorted({int(gap) - flight['frames'] for gap, flight in zip(gaps, whole)})}")
    print(f"  starts 16 above the wizard, within a pixel of his place across: "
          f"{all(f['from'][1] == f['wizard'][1] - 16 and abs(f['from'][0] - f['wizard'][0]) <= 1 for f in flights)}")
    print(f"  sideways speed is 0x40 with Pit to the right and 0xB0 with Pit to the left: "
          f"{all(speed == (0x40 if pit_right else 0xB0) for speed, pit_right in sides)} ({len(sides)} throws)")
    print(f"  the starting rise is always 0x80 (high) or 0xA0 (low): {all(first in (0x80, 0xA0) for first, _ in kinds)}; "
          f"high {sum(first == 0x80 for first, _ in kinds)}, low {sum(first == 0xA0 for first, _ in kinds)}")
    print(f"  highest point, pixels above where it started: high throws {sorted({f['from'][1] - f['top'] for f in whole if f['start'] < 0xA0})}, "
          f"low throws {sorted({f['from'][1] - f['top'] for f in whole if f['start'] >= 0xA0})}")
    print(f"  every flight ended low on the screen (0xEC or more down) or at its side: "
          f"{all(f['ended at'][1] >= 0xEC or f['ended at'][0] >= 0xF4 or f['ended at'][0] < 4 for f in whole)}")
    print(f"  frames in flight on which the rules gave the eggplant's place and speed exactly: {agree} of {checked}")
    xs = [b(after, ENEMY_SLOTS[0] + 3) for _, after in rows]
    steps = np.diff(xs)
    print(f"  the wizard: across from {min(xs)} to {max(xs)}; moves in a frame {sorted(set(steps.tolist()))}; "
          f"{int(np.abs(steps).sum())} pixels in {len(steps)} frames; turned round {int((np.diff(np.sign(steps[steps != 0])) != 0).sum())} times")

    # How fast can he throw? Once he has landed, hold him near the right-hand wall with Pit just right of him.
    for wizard_x, pit_x in ((0xD0, 0xD8),):  # any nearer the wall and Pit is in the doorway and leaves the room
        emulator.load(start)
        for _ in range(150):
            keep_pit_safe()
            emulator.step((), 1)

        def crowded():
            keep_pit_safe()
            level._poke(emulator, PIT_X, [pit_x])
            level._poke(emulator, ENEMY_SLOTS[0] + 3, [wizard_x])

        rows = watch(emulator, 600, crowded)
        throws = [frame for frame, (before, after) in enumerate(rows) if b(before, EGGPLANT) == GONE and b(after, EGGPLANT) != GONE]
        print(f"with the wizard held {wizard_x} across and Pit at {pit_x}, by the right wall: {len(throws)} throws in 600 frames, "
              f"frames from one to the next {sorted(set(np.diff(throws).tolist()))}")

    # A hit, and what the curse does to shooting.
    emulator.load(start)
    hit = None
    for frame in range(600):
        emulator.step((), 1)
        if b(emulator.memory(), CURSED):
            hit = frame
            break
    print(f"left alone, Pit is cursed on frame {hit}")
    for name, snapshot in (("as himself", start), ("cursed", emulator.save())):
        emulator.load(snapshot)
        seen = False
        for _ in range(40):
            emulator.step(("B",), 1)
            level._poke(emulator, PIT_FLASHING, [0x7F])
            seen |= any(b(emulator.memory(), 0x0700 + slot) != GONE for slot in (0x38, 0x3C, 0x40, 0x44))
        print(f"  pressing shoot {name}: an arrow appears: {seen}")
    emulator.close()


if __name__ == "__main__":
    main()
