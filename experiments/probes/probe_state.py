"""How does the game mark death, and how does it keep track of height?

Run from the repository root (the folder argument is optional, for screenshots):
    venv/bin/python experiments/probes/probe_state.py /some/folder

It first runs the climbing search (seed 0, 12,000 tries, about a minute) to get
positions spread up stage 1-1, then checks, with fixed inputs:
  1. standing still at the stage start for 12,000 frames: is the player hurt?
  2. height: does (0x04D1 - 1) * 240 + (239 - 0x00FD) mod 240 - 1 equal the
     climb measured by adding up scroll movements?
  3. falling off the bottom of the screen: what does memory show?
  4. health running out from enemy hits (seed 5): what does memory show?
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from climb_search import search  # noqa: E402
from common import start_game, write_png  # noqa: E402

HEALTH, PLAYER_Y, PLAYER_STATE, PLAYER_X, SCROLL_Y, SCREENS = 0xA6, 0x720, 0x721, 0x723, 0xFD, 0x4D1


def height(ram):
    return (ram[SCREENS] - 1) * 240 + (239 - ram[SCROLL_Y]) % 240 - 1


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    game, archive, _ = search(0, 12000, quiet=True)
    positions = sorted(archive.values(), key=lambda item: (item[2], item[3]))
    start = positions[0][0]

    game.load(start)
    lowest = 99
    for _ in range(400):
        game.step(frames=30)
        lowest = min(lowest, game.ram()[HEALTH])
    print(f"1. standing still for 12,000 frames at the stage start: lowest health {lowest}")

    states = sorted({item[1][PLAYER_STATE] for item in positions})
    alive = [item for item in positions if item[1][PLAYER_STATE] == 128]
    gone = [item for item in positions if item[1][PLAYER_STATE] == 0]
    wrong = [item for item in alive if height(item[1]) != item[2]]
    print(f"2. {len(positions)} saved positions; values of 0x0721: {states}")
    print(f"   0x0721 = 128 in {len(alive)}; height formula agrees with the measured climb in "
          f"{len(alive) - len(wrong)}, top measured {max(item[2] for item in alive)} pixels")
    for item in wrong:
        ram = item[1]
        print(f"   disagreement: formula {height(ram)}, measured {item[2]}, 0x04D1 {ram[SCREENS]}, 0x00FD {ram[SCROLL_Y]}")
    print(f"   0x0721 = 0 in {len(gone)}; 0x0720 there: {sorted({item[1][PLAYER_Y] for item in gone})}")
    print("   0x001A + 0x04D1 = 256 in every position with 0x0721 = 128:",
          all(item[1][0x1A] + item[1][SCREENS] == 256 for item in alive))

    state = next(item for item in alive if item[2] >= 480 and item[1][HEALTH] >= 3)
    game.load(state[0])
    for step in range(600):
        game.step(*(("LEFT",) if (step // 40) % 2 == 0 else ("RIGHT",)), frames=4)
        ram = game.ram()
        if ram[PLAYER_STATE] != 128:
            break
    print(f"3. walking back and forth from {state[2]} pixels up: after {4 * (step + 1)} frames 0x0721 = "
          f"{ram[PLAYER_STATE]}, 0x0720 = {ram[PLAYER_Y]}, health {ram[HEALTH]}")
    for wait in (100, 100, 300):
        game.step(frames=wait)
        ram = game.ram()
        print(f"   {wait} frames later: 0x0721 = {ram[PLAYER_STATE]}, 0x0720 = {ram[PLAYER_Y]}, health byte {ram[HEALTH]}")
        if out:
            write_png(out / f"fall_{game.frame}.png", game.screen())

    rng = np.random.default_rng(5)
    weak = [item for item in alive if item[1][HEALTH] == 1]
    print(f"4. {len(weak)} saved positions with health 1")
    shown = 0
    for item in weak:
        game.load(item[0])
        for step in range(1500):
            game.step(*[(), ("LEFT",), ("RIGHT",), ("B",)][rng.integers(4)], frames=4)
            ram = game.ram()
            if ram[PLAYER_STATE] != 128:
                break
        if ram[PLAYER_STATE] != 128 and ram[PLAYER_Y] < 220:
            shown += 1
            line = f"   hit after {4 * (step + 1)} frames: health {ram[HEALTH]}, 0x0721 = {ram[PLAYER_STATE]}, 0x0720 = {ram[PLAYER_Y]}"
            for wait in (80, 150):
                game.step(frames=wait)
                ram = game.ram()
                line += f"; {wait} later health byte {ram[HEALTH]}, 0x0721 = {ram[PLAYER_STATE]}, 0x0720 = {ram[PLAYER_Y]}"
            print(line)
            if out:
                write_png(out / f"hit_{shown}.png", game.screen())
        if shown == 3:
            break
    print(f"   deaths by enemy hit seen: {shown}")


if __name__ == "__main__":
    main()
