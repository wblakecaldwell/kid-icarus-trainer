"""Does the walk across the score screen after stage 1-1 take any notice of the buttons?

Run from the repository root:
    venv/bin/python experiments/probes/probe_score_corridor.py

Plays tests/data/stage1_clear.replay.json to just inside the exit door, then
tries five different sets of button presses for the walk and compares where the
player is and when the stage number changes. No seed; every input is fixed.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src import replay as replays  # noqa: E402
from src import state  # noqa: E402
from src.emulator import Emulator  # noqa: E402

INSIDE_DOOR = 8020
MASH = [("LEFT",), ("A",), ("B",), ("UP",), ("DOWN",), ("LEFT", "A")]
TRIALS = {
    "nothing": lambda i: (),
    "LEFT": lambda i: ("LEFT",),
    "LEFT and jump": lambda i: ("LEFT", "A"),
    "START now and then": lambda i: ("START",) if i % 40 < 4 else (),
    "everything mashed": lambda i: MASH[i % len(MASH)],
}


def main():
    replay = replays.load(REPO / "tests" / "data" / "stage1_clear.replay.json")
    buttons = [held for held, frames in replay["inputs"] for _ in range(frames)]
    with Emulator() as emulator:
        for held in buttons[:INSIDE_DOOR]:
            emulator.step(held)
        snapshot = emulator.save()
        for name, choose in TRIALS.items():
            emulator.load(snapshot)
            before, across, cleared_after = state.read(emulator), [], None
            for i in range(300):
                emulator.step(choose(i))
                now = state.read(emulator)
                if state.cleared(before, now):
                    cleared_after = i + 1
                if i % 60 == 59:
                    across.append(now.x)
                before = now
            print(f"{name:20s} across every 60 frames {across}  stage cleared after {cleared_after} frames")


if __name__ == "__main__":
    main()
