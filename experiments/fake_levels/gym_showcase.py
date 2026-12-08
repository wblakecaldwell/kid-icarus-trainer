"""Draws proven gym levels side by side, one of each kind with a bar between them, as pictures to show people.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.gym_showcase POOL_NAME PICTURE_NAME [HOW_MANY]

For a training run, POOL_NAME
is the pool the run trained on and PICTURE_NAME is the run's folder name:
    venv/bin/python -m experiments.fake_levels.gym_showcase first-test 015-first_test

It writes HOW_MANY pictures (3 unless told otherwise) into `gym-levels/`,
beside `repo/`: PICTURE_NAME-levels-1.png, -2.png and so on. Each holds one
proven level of every kind in the pool, the plainest kind on the left, with
the kind's name over it (for a pool of one kind, SIDE_BY_SIDE of its levels); the first picture takes each kind's first proven
level, the second its second, and so on. For the two kinds that have drops
through thin floors, levels that have one are taken first. Levels are drawn as
gym_picture.py draws them: the ground and the exit door only. The pictures
hold the game's graphics, so they are not committed.
"""

import json
import sys

import numpy as np

from experiments.fake_levels import gym_maker
from experiments.fake_levels.level import Piece
from experiments.fake_levels.picture_level import ENLARGE, OUT, Painter
from experiments.probes.common import write_png
from experiments.train_gym.pool import POOLS

KINDS = ("flat", "wide-short", "flat-stretches", "mixed-jumps", "long-jumps", "thin-floors", "everything") + tuple(gym_maker.SHAPES) + ("cave", "low-cave", "chute", "up-through")
SIDE_BY_SIDE = 4   # when a pool holds one kind only, this many of its levels go in each picture
BAR, BAR_COLOUR, LABELS = 12 * ENLARGE, (110, 110, 120), 84

# Capital letters five dots wide and seven tall, only the ones the kinds' names use. No drawing package is installed.
LETTERS = {
    "A": ".###.|#...#|#...#|#####|#...#|#...#|#...#", "C": ".###.|#...#|#....|#....|#....|#...#|.###.",
    "B": "####.|#...#|#...#|####.|#...#|#...#|####.", "K": "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#",
    "D": "####.|#...#|#...#|#...#|#...#|#...#|####.", "E": "#####|#....|#....|####.|#....|#....|#####",
    "F": "#####|#....|#....|####.|#....|#....|#....", "G": ".###.|#...#|#....|#.###|#...#|#...#|.###.",
    "H": "#...#|#...#|#...#|#####|#...#|#...#|#...#", "I": ".###.|..#..|..#..|..#..|..#..|..#..|.###.",
    "J": "..###|...#.|...#.|...#.|...#.|#..#.|.##..", "L": "#....|#....|#....|#....|#....|#....|#####",
    "M": "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#", "N": "#...#|##..#|#.#.#|#.#.#|#..##|#...#|#...#",
    "O": ".###.|#...#|#...#|#...#|#...#|#...#|.###.", "P": "####.|#...#|#...#|####.|#....|#....|#....",
    "R": "####.|#...#|#...#|####.|#.#..|#..#.|#...#", "S": ".####|#....|#....|.###.|....#|....#|####.",
    "T": "#####|..#..|..#..|..#..|..#..|..#..|..#..", "U": "#...#|#...#|#...#|#...#|#...#|#...#|.###.",
    "V": "#...#|#...#|#...#|#...#|#...#|.#.#.|..#..", "W": "#...#|#...#|#...#|#.#.#|#.#.#|##.##|#...#",
    "X": "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#", "Y": "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
    "-": ".....|.....|.....|.###.|.....|.....|.....",
}
DOT = 5   # how many pixels of the picture one dot of a letter is


def lettering(words):
    """The words in capitals as a grid of True and False, DOT pixels to the dot, a dot's gap between letters."""
    rows = [[] for _ in range(7)]
    for letter in words.upper():
        for row, dots in zip(rows, LETTERS[letter].split("|")):
            row += [dot == "#" for dot in dots] + [False]
    return np.array(rows).repeat(DOT, axis=0).repeat(DOT, axis=1)


def in_order(pool, kind):
    """A kind's proven levels, those with a drop through a thin floor first."""
    from experiments.train_gym.env import pool_of
    name = pool_of(pool, kind)   # a run's setting may name several pools, "a+b"
    if name is None:
        return []
    path = POOLS / name / f"{kind}.jsonl"
    levels = [gym_maker.make_level(kind, json.loads(line)["seed"]) for line in path.read_text().splitlines()]
    return sorted(levels, key=lambda level: not any(step.kind == gym_maker.DROP for step in level.steps))


def main():
    pool, name, how_many = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
    painter = Painter()
    pieces = (gym_maker.FLOORS + (gym_maker.EXIT_DOOR,) + gym_maker.WALLS + gym_maker.SCENERY + gym_maker.DIP_FLOORS
              + gym_maker.LEDGES)
    for floor in pieces:   # show each piece once, in a clear part of the screen, to cut its blocks out
        painter.learn(1, [Piece(5, 8, floor.piece, floor.colours)])
    kinds = {kind: in_order(pool, kind) for kind in KINDS}
    kinds = {kind: levels for kind, levels in kinds.items() if levels}
    if len(kinds) == 1:   # one kind only: several of its levels side by side in each picture
        (kind, levels), = kinds.items()
        kinds = {f"{kind}-{place}": levels[place::SIDE_BY_SIDE] for place in range(SIDE_BY_SIDE)}
    OUT.mkdir(exist_ok=True)
    for number in range(how_many):
        levels = [levels[number] for levels in kinds.values() if len(levels) > number]
        pictures = []
        for level in levels:
            stack = [painter.screen_picture(pieces) for pieces in gym_maker.to_screens(level)[:level.screens]]
            pictures.append(np.concatenate(stack[::-1]).repeat(ENLARGE, axis=0).repeat(ENLARGE, axis=1))
        tall = max(picture.shape[0] for picture in pictures)
        parts = []
        for level, picture in zip(levels, pictures):
            full = np.zeros((LABELS + tall, picture.shape[1], 3), np.uint8)
            full[LABELS + tall - picture.shape[0]:] = picture   # a one-screen level sits at the bottom
            words = lettering(level.kind)
            top, left = (LABELS - words.shape[0]) // 2, (picture.shape[1] - words.shape[1]) // 2
            full[top:top + words.shape[0], left:left + words.shape[1]][words] = 255
            parts += [full, np.full((LABELS + tall, BAR, 3), BAR_COLOUR, np.uint8)]
        sheet = np.concatenate(parts[:-1], axis=1)
        out = OUT / f"{name}-levels-{number + 1}.png"
        write_png(out, sheet)
        print(f"saved {out.name}: {sheet.shape[1]} by {sheet.shape[0]}; " + ", ".join(f"{level.kind} seed {level.seed}" for level in levels))


if __name__ == "__main__":
    main()
