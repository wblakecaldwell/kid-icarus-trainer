"""Turns a search's trip through the door at the top of stage 1-1 into a replay.

Run from the repository root:
    venv/bin/python experiments/make_clear_replay.py SEARCH_PICKLE OUTPUT_FILE [START_REPLAY]

START_REPLAY is the replay the search began from, if it did not begin at the
start of stage 1-1; its buttons are played first.

SEARCH_PICKLE is a search_SEED.pkl written by experiments/stage1_search.py. The
search saves, as an "event", any try in which height suddenly drops; near the
top of the stage that is the player going through the exit door. This takes
the quickest such event, plays its buttons from power-on through the recorder
in src/replay.py, lets the game run on, and reports what the stage byte at
0x0130 does. A search product: a tool, never a result (D-003, D-006).
The seed 2 output is kept as tests/data/stage1_clear.replay.json (spec 004).
"""

import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import replay as replays  # noqa: E402
from src import state as states  # noqa: E402
from src.emulator import Emulator  # noqa: E402

START = (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320))
STAGE_BYTE = 0x130
AFTER = 480  # frames to keep recording after the door


def main():
    source, target = sys.argv[1], Path(sys.argv[2])
    events = pickle.load(open(source, "rb"))["events"]
    if any("stage_after" in e for e in events):
        # newer searches check each event themselves: keep those where the stage number went up
        exits = [e for e in events if e["stage_after"] == e["stage_byte"] + 1]
    else:
        highest = max(event["from_height"] for event in events)
        exits = [e for e in events if e["from_height"] > highest - 240]
    event = min(exits, key=lambda e: e["frames"])
    start = list(START)
    if len(sys.argv) > 3:
        start = [(tuple(held), frames) for held, frames in replays.load(sys.argv[3])["inputs"]]
    with Emulator() as emulator:
        recorder = replays.Recorder(emulator)
        seen = []
        for buttons, frames in start + list(event["presses"]) + [((), AFTER)]:
            for _ in range(frames):
                recorder.step(buttons)
                memory = emulator.memory()
                now = (memory[0][STAGE_BYTE], states.from_memory(memory).status)
                if not seen or seen[-1][1:] != now:
                    seen.append((emulator.frame, *now))
        replay = recorder.finish()
    target.parent.mkdir(parents=True, exist_ok=True)
    replays.save(replay, target)
    print(f"door reached from {event['from_height']} pixels up; replay of {replay['frames']} frames, "
          f"about {replay['frames'] / 60:.0f} seconds")
    print("frame, stage byte, status, each time either changed:", seen)


if __name__ == "__main__":
    main()
