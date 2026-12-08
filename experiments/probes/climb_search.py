"""A simple search that climbs stage 1-1 using snapshots, to learn about the game.

Run from the repository root (the folder argument is optional; screenshots and
the best snapshot go there):
    venv/bin/python experiments/probes/climb_search.py 0 20000 /some/folder

Arguments: seed, number of tries, output folder. It keeps one snapshot for each
small region it has reached (height and horizontal position), picks one near
the top, presses random buttons for 48 frames, and keeps anything new. This is
search, not a trained player: under D-006 what it finds is a tool, never a
result.
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Game, start_game, write_png  # noqa: E402

HEALTH, PLAYER_Y, PLAYER_X, SCROLL_Y, STAGE = 0xA6, 0x720, 0x723, 0xFD, 0x130
ACTIONS = [(), ("RIGHT",), ("LEFT",), ("A",), ("RIGHT", "A"), ("LEFT", "A"), ("RIGHT", "A"), ("LEFT", "A"), ("B",)]


def search(seed, tries, quiet=False):
    """Run the search; return the game, the saved positions, and any stage changes seen."""
    rng = np.random.default_rng(seed)
    game = Game()
    start_game(game)
    first = game.ram()

    def cell(height, ram):
        return (height // 16, ram[PLAYER_X] // 32)

    # each entry: snapshot, memory, pixels scrolled so far, frames since stage start,
    # and the (buttons, frames) presses that led there from the stage start
    archive = {cell(240 - first[PLAYER_Y], first): (game.save(), first, 0, 0, ())}
    cleared = []
    began = time.time()
    for attempt in range(tries):
        keys = sorted(archive, reverse=True)
        chosen = keys[min(int(rng.exponential(4)), len(keys) - 1)]
        state, ram, scrolled, frames, presses = archive[chosen]
        game.load(state)
        dead = False
        for _ in range(3):
            before = game.ram()[SCROLL_Y]
            action = ACTIONS[rng.integers(len(ACTIONS))]
            presses = presses + ((action, 16),)
            game.step(*action, frames=16)
            ram = game.ram()
            moved = (before - ram[SCROLL_Y]) % 240
            scrolled += moved
            frames += 16
            # health gone, or the view jumped: a door was entered or the stage changed
            if ram[HEALTH] == 0 or moved > 64 or ram[STAGE] != first[STAGE]:
                dead = True
                if ram[STAGE] != first[STAGE]:
                    cleared.append((frames, game.save(), ram))
                break
        if dead:
            continue
        height = scrolled + 240 - ram[PLAYER_Y]
        found = cell(height, ram)
        if found not in archive:
            archive[found] = (game.save(), ram, scrolled, frames, presses)
        if attempt % 2000 == 0 and not quiet:
            print(f"try {attempt}: {len(archive)} regions, top height {max(archive)[0] * 16}, "
                  f"{time.time() - began:.0f}s", flush=True)

    return game, archive, cleared


def main():
    seed, tries = int(sys.argv[1]), int(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    game, archive, cleared = search(seed, tries)
    top = max(archive)
    state, ram, scrolled, frames, _ = archive[top]
    print(f"finished: {len(archive)} regions; highest reached {scrolled + 240 - ram[PLAYER_Y]} pixels above the "
          f"bottom of the first screen, {frames} frames after the stage began")
    print("memory at the top: 0x0130 =", ram[0x130], " score bytes =", ram[0x131:0x134].hex(),
          " hearts bytes =", ram[0x14A:0x14C].hex(), " health =", ram[HEALTH])
    print("times the stage number at 0x0130 changed:", len(cleared))
    if cleared:
        frames, state, ram = min(cleared, key=lambda item: item[0])
        print(f"earliest change: {frames} frames after the stage began; 0x0130 = {ram[STAGE]}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        game.load(state)
        write_png(out / "climb_top.png", game.screen())
        if cleared:
            game.load(min(cleared, key=lambda item: item[0])[1])
            write_png(out / "climb_stage_change.png", game.screen())
            game.step(frames=600)
            write_png(out / "climb_stage_change_later.png", game.screen())
        with open(out / f"climb_{seed}.pkl", "wb") as handle:
            pickle.dump({"archive": archive, "cleared": cleared}, handle)


if __name__ == "__main__":
    main()
