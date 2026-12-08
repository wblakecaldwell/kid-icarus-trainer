"""Writes tests/data/first_steps.replay.json: a short fixed run of stage 1-1.

Run once from the repository root; the file it writes is pinned by
tests/test_pins.py, so running it again must reproduce the same file:
    venv/bin/python -m tests.make_first_steps_replay
"""

from pathlib import Path

from src import replay as replays
from src.emulator import Emulator

PATH = Path(__file__).parent / "data" / "first_steps.replay.json"

# buttons held, and for how many frames
SCRIPT = [
    ((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320),  # title, menu, stage begins
    (("RIGHT",), 30), ((), 20),  # stop short of the ledge's edge, so the jump below is a real one
    (("A",), 12), ((), 40),
    (("B",), 4), ((), 12), (("B",), 4), ((), 12), (("B",), 4), ((), 12),
    (("LEFT",), 20), ((), 20),
    (("RIGHT", "A"), 14), (("RIGHT",), 30), ((), 30),
    (("UP", "B"), 4), ((), 16), (("UP", "B"), 4), ((), 16),
    (("DOWN",), 30), ((), 20),
    (("LEFT", "A"), 14), (("LEFT",), 20), ((), 60),
]


def record():
    with Emulator() as emulator:
        recorder = replays.Recorder(emulator)
        for buttons, frames in SCRIPT:
            recorder.step(buttons, frames)
        return recorder.finish()


if __name__ == "__main__":
    replays.save(record(), PATH)
    print("wrote", PATH)
