"""Finds the harp in stage 1, makes Pit touch it, and prints what changes.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_harp [FOLDER_FOR_SCREENSHOTS]

It follows the search's route (experiments/replays/stage2_clear_search_seed1.replay.json)
to frame 3240, where the harp is on screen, then tries seeded random button
presses until Pit touches it, then tries seeded random presses again for ten
seconds and keeps the try that ends with the most hammers. Seed 0; the same
run gives the same output.

The item slot it reads (found by this probe, not from a source):
0x0750 down the screen, 0x0751 129 while an item is there, 0x0752 which item
(0 harp, 1 the health cup), 0x0753 across the screen.
"""

import sys
from pathlib import Path

import numpy as np

from experiments.probes.common import write_png
from src import replay as replays
from src import state as states
from src.emulator import Emulator

ROUTE = "experiments/replays/stage2_clear_search_seed1.replay.json"
START_FRAME = 3240
ITEM_Y, ITEM_THERE, ITEM_KIND, ITEM_X = 0x750, 0x751, 0x752, 0x753
HAMMERS = 0x14F
CHOICES = [("RIGHT",), ("RIGHT", "A"), ("A",), (), ("LEFT",), ("LEFT", "A"), ("B",), ("UP", "B")]
HOLD = 6
AFTER = 600


def ram(emulator):
    memory = emulator.memory()
    return np.frombuffer(b"".join(bytes(memory[s]) for s in sorted(memory) if s < 0x800), dtype=np.uint8).copy()


def touched(before, after):
    """The item went while it was on screen and Pit was alive: he took it."""
    return before[ITEM_THERE] == 129 and after[ITEM_THERE] == 128 and before[ITEM_Y] < 225 and after[0x721] == 128


def reach_harp(emulator, snapshot, rng):
    for trial in range(200):
        emulator.load(snapshot)
        before = ram(emulator)
        for _ in range(60):
            held = CHOICES[rng.integers(len(CHOICES))]
            for _ in range(HOLD):
                emulator.step(held)
                after = ram(emulator)
                if touched(before, after):
                    return trial, before, after
                before = after
            if after[0x721] != 128:
                break
    raise SystemExit("the harp was not reached")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    emulator = Emulator()
    for held, frames in replays.load(ROUTE)["inputs"]:
        for _ in range(frames):
            emulator.step(tuple(held))
            if emulator.frame == START_FRAME:
                break
        if emulator.frame == START_FRAME:
            break
    first = ram(emulator)
    print(f"frame {START_FRAME}: {states.read(emulator).describe()}")
    print(f"item slot: kind {first[ITEM_KIND]}, there {first[ITEM_THERE]}, "
          f"{first[ITEM_X]} across, {first[ITEM_Y]} down")
    if out:
        write_png(out / "harp_before.png", emulator.screen())

    rng = np.random.default_rng(0)
    trial, before, after = reach_harp(emulator, emulator.save(), rng)
    reading = states.read(emulator)
    print(f"touched on try {trial}: {reading.describe()}")
    changed = [a for a in np.nonzero(before != after)[0] if a < 0x200 or 0x300 <= a < 0x400 or a >= 0x700]
    at_touch = emulator.save()

    # What happens if Pit then stands still.
    still = [after]
    for i in range(AFTER):
        emulator.step(())
        still.append(ram(emulator))
        if out and i + 1 in (2, 60, 240, 480):
            write_png(out / f"harp_after_{i + 1}.png", emulator.screen())
    still = np.stack(still)
    print("memory that changed on the frame of the touch (before, after, then 1, 2, 5, 10 seconds on, standing still):")
    for a in changed:
        later = [int(still[k, a]) for k in (60, 120, 300, 600)]
        if len(set(later)) > 2 and a not in (0x14, 0xEF, 0xF0):
            continue  # changes all the time anyway
        print(f"  0x{a:04X}: {before[a]} -> {after[a]}, then {later}")
    print("hammers standing still:", sorted(set(int(v) for v in still[:, HAMMERS])),
          "health:", [int(still[k, 0xA6]) for k in (0, 120, 300, 600)])

    # What happens if he moves about: keep the try that collects the most hammers.
    best = (-1, None)
    for trial in range(40):
        emulator.load(at_touch)
        trace = []
        for _ in range(AFTER // HOLD):
            held = CHOICES[rng.integers(len(CHOICES))]
            emulator.step(held, frames=HOLD)
            now = ram(emulator)
            trace.append((int(now[HAMMERS]), int(now[0xA6]), int(now[0x721])))
            if now[0x721] != 128:
                break
        hammers = max(t[0] for t in trace)
        if hammers > best[0]:
            best = (hammers, trace)
    print("most hammers in 40 tries of moving about for ten seconds:", best[0])
    print("  (hammers, health, status) once a second:", best[1][::10])
    emulator.close()


if __name__ == "__main__":
    main()
