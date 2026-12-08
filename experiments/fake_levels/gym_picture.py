"""Draws a level from gym_maker.py as one tall picture, bottom of the level at the bottom.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.gym_picture KIND FIRST_SEED HOW_MANY

The pictures go in `gym-levels/`, beside `repo/`, named after the kind and the
seed. They hold the game's graphics, so they are not committed. As in
`picture_level.py`, the picture is put together from cut-outs of each kind of
block, and shows the ground and the exit door only.
"""

import sys

import numpy as np

from experiments.fake_levels import gym_maker
from experiments.fake_levels.level import Piece
from experiments.fake_levels.picture_level import ENLARGE, OUT, Painter
from experiments.probes.common import write_png


def main():
    kind, first, how_many = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    painter = Painter()
    for floor in gym_maker.FLOORS + (gym_maker.EXIT_DOOR,):   # show each floor once, in a clear part of the screen, to cut its blocks out
        painter.learn(1, [Piece(5, 8, floor.piece, floor.colours)])
    OUT.mkdir(exist_ok=True)
    for seed in range(first, first + how_many):
        level = gym_maker.make_level(kind, seed)
        stack = [painter.screen_picture(pieces) for pieces in gym_maker.to_screens(level)[:level.screens]]
        whole = np.concatenate(stack[::-1]).repeat(ENLARGE, axis=0).repeat(ENLARGE, axis=1)
        out = OUT / f"gym-{kind}-seed-{seed:03d}.png"
        write_png(out, whole)
        print(f"saved {out.name}: {len(level.floors)} platforms")


if __name__ == "__main__":
    main()
