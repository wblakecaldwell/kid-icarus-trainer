"""Builds the bank of starting points for training from the searches' saved positions.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.make_bank OUTPUT_FILE SEARCH_PICKLE [SEARCH_PICKLE ...]

Each SEARCH_PICKLE is a search_SEED.pkl from experiments/stage1_search.py, for
any stage. From each it keeps up to 3 positions for every 48 pixels of height,
the healthiest first, where the player is playing. Snapshots hold game content:
keep the output under a runs/ folder, which git ignores.
"""

import pickle
import sys
from pathlib import Path
from collections import defaultdict

from src import state as states


def main():
    target, sources = sys.argv[1], sys.argv[2:]
    bank = []
    for source in sources:
        archive = pickle.load(open(source, "rb"))["archive"]
        bands = defaultdict(list)
        for snapshot, reading, frames, _ in archive.values():
            if reading.status == states.PLAYING:
                bands[(reading.height + 240 - reading.y) // 48].append((-reading.health, frames, snapshot))
        kept = [snapshot for band in sorted(bands) for _, _, snapshot in sorted(bands[band])[:3]]
        bank += kept
        print(f"{source}: {len(kept)} starting points over {len(bands)} height bands")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        pickle.dump(bank, handle)
    print(f"{len(bank)} starting points written")


if __name__ == "__main__":
    main()
