"""Turns a search's saved positions into a bank of starting points for training.

Run from the repository root:
    venv/bin/python -m experiments.train_height.make_snapshots SEARCH_PICKLE OUTPUT_FILE

SEARCH_PICKLE is a search_SEED.pkl written by experiments/stage1_search.py. The
bank keeps positions where the player is playing with at least 2 health, at
most 4 for each 48 pixels of height, so no part of the stage dominates.
Snapshots hold game content, so the output belongs in a runs/ folder, which git
ignores, or outside the repository.
"""

import pickle
import sys
from collections import defaultdict

from src import state as states


def main():
    source, target = sys.argv[1], sys.argv[2]
    archive = pickle.load(open(source, "rb"))["archive"]
    bands = defaultdict(list)
    for snapshot, reading, frames, _ in archive.values():
        if reading.status == states.PLAYING and reading.health >= 2:
            bands[(reading.height + 240 - reading.y) // 48].append((-reading.health, frames, snapshot))
    bank = [snapshot for band in sorted(bands) for _, _, snapshot in sorted(bands[band])[:4]]
    with open(target, "wb") as handle:
        pickle.dump(bank, handle)
    print(f"{len(bank)} starting points across {len(bands)} height bands, "
          f"up to about {max(bands) * 48} pixels")


if __name__ == "__main__":
    main()
