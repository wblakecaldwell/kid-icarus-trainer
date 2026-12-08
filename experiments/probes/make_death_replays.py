"""Makes two replays that end in a death, for the state reader's tests (spec 003).

Run from the repository root, giving a folder to write into:
    venv/bin/python experiments/probes/make_death_replays.py /some/folder

It runs the climbing search (seed 0, 12,000 tries), then:
  climb_and_fall: follows the search's buttons to a position about two screens
      up, then walks back and forth until the player falls off the screen.
  climb_and_hit: follows them to the earliest position with health at 1, then
      presses buttons at random (seed 5) until an enemy finishes him.
Each is then played again from power-on through the recorder in src/replay.py,
which writes the replay file. These are search products: tools, never results
(D-006).
"""

import gc
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO))

from climb_search import search  # noqa: E402

from src import replay as replays  # noqa: E402
from src.emulator import Emulator  # noqa: E402

HEALTH, PLAYER_Y, PLAYER_STATE = 0xA6, 0x720, 0x721
START = (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320))  # as common.start_game
AFTERMATH = 420  # frames to keep recording after the death, to show what the game does next


def find_routes():
    game, archive, _ = search(0, 12000, quiet=True)
    alive = sorted((item for item in archive.values() if item[1][PLAYER_STATE] == 128),
                   key=lambda item: (item[2], item[3]))

    fall_from = next(item for item in alive if item[2] >= 480 and item[1][HEALTH] >= 3)
    game.load(fall_from[0])
    fall = list(fall_from[4])
    for step in range(600):
        action = ("LEFT",) if (step // 40) % 2 == 0 else ("RIGHT",)
        fall.append((action, 4))
        game.step(*action, frames=4)
        if game.ram()[PLAYER_STATE] != 128:
            break

    rng = np.random.default_rng(5)
    hit = None
    for item in sorted((item for item in alive if item[1][HEALTH] == 1), key=lambda item: item[3]):
        game.load(item[0])
        presses = list(item[4])
        for step in range(1500):
            action = [(), ("LEFT",), ("RIGHT",), ("B",)][rng.integers(4)]
            presses.append((action, 4))
            game.step(*action, frames=4)
            ram = game.ram()
            if ram[PLAYER_STATE] != 128:
                break
        if ram[HEALTH] == 0 and ram[PLAYER_Y] < 220:
            hit = presses
            break
    del game
    gc.collect()
    return fall, hit


def record(presses):
    with Emulator() as emulator:
        recorder = replays.Recorder(emulator)
        for buttons, frames in list(START) + list(presses) + [((), AFTERMATH)]:
            recorder.step(buttons, frames)
        return recorder.finish()


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fall, hit = find_routes()
    for name, presses in (("climb_and_fall", fall), ("climb_and_hit", hit)):
        replay = record(presses)
        replays.save(replay, out / f"{name}.replay.json")
        print(f"{name}: {replay['frames']} frames, about {replay['frames'] / 60:.0f} seconds")


if __name__ == "__main__":
    main()
