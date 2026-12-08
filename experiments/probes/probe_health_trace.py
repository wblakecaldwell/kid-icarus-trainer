"""Prints every change in health and stage along a replay.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_health_trace [REPLAY_FILE]

REPLAY_FILE defaults to experiments/replays/stage2_clear_search_seed1.replay.json,
the search's route through the first two stages. Each line is the frame, the
game's stage number, the health reading and the player's status. No seed;
the replay fixes every input.
"""

import sys

from src import replay as replays
from src import state as states
from src.emulator import Emulator

DEFAULT = "experiments/replays/stage2_clear_search_seed1.replay.json"


def main():
    replay = replays.load(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    emulator, before = Emulator(), None
    for held, frames in replay["inputs"]:
        for _ in range(frames):
            emulator.step(tuple(held))
            reading = states.read(emulator)
            if (reading.health, reading.stage) != before:
                print(f"frame {emulator.frame}: stage {reading.stage}, health {reading.health}, {reading.status}")
                before = (reading.health, reading.stage)
    print("frames played:", emulator.frame)
    emulator.close()


if __name__ == "__main__":
    main()
