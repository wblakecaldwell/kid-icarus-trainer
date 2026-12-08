"""Checks whether the 1-block step down in switchback gym levels can be skipped.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_skip_dip [POOL] [workers=8]

For each level in the pool (switchback-sample unless told otherwise) and each
of its step-downs in turn, a copy of the level is made whose route leaves out
that one low floor: from the end of the run of floors it jumps straight onto
the ledge by the wall. The low floor is still drawn, as scenery, so the level
looks the same; only the route the checker follows changes. The checker
(gym_prove.py) then tries to finish that copy unhurt. If it does, that
step-down can be skipped: a player need not go down before going up there.

The checker tries a handful of jumps for each step, so "not skipped" means
the checker could not do it, not that nobody could. Nothing learns here.
"""

import json
import multiprocessing
import sys
from dataclasses import replace

from experiments.fake_levels import gym_maker, gym_prove
from experiments.fake_levels.gym_maker import JUMP, WALK
from experiments.train_gym.pool import POOLS


def skips(level):
    """The level with each step-down left out in turn: [(which, the copy)]."""
    out = []
    steps, platforms = list(level.steps), list(level.platforms)
    for index in range(len(steps) - 1):
        down, up = steps[index], steps[index + 1]
        if down.kind == WALK and down.up < 0 and up.kind == JUMP and up.up > 0:
            low = platforms[index + 1]
            shortcut = gym_maker.Step(JUMP, down.way, down.here, up.there, "")
            copy = replace(level, platforms=tuple(platforms[:index + 1] + platforms[index + 2:]),
                           steps=tuple(steps[:index] + [shortcut] + steps[index + 2:]), scenery=level.scenery + (low,))
            out.append((len(out) + 1, copy, shortcut))
    return out


def _start():
    global climber
    from experiments.fake_levels.prove import Climber
    climber = Climber()


def _try(task):
    seed, which = task
    level = gym_maker.make_level("switchback", seed)
    _, copy, shortcut = skips(level)[which - 1]
    pressed, failed = gym_prove.climb(climber, copy)
    return seed, which, shortcut, pressed is not None, failed


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    pool = words[0] if words else "switchback-sample"
    seeds = [json.loads(line)["seed"] for line in (POOLS / pool / "switchback.jsonl").read_text().splitlines()]
    tasks = [(seed, which) for seed in seeds for which, _, _ in skips(gym_maker.make_level("switchback", seed))]
    with multiprocessing.get_context("spawn").Pool(int(options.get("workers", 8)), _start) as workers:
        results = workers.map(_try, tasks)
    skipped = 0
    for seed, which, shortcut, done, failed in results:
        # The route stops at the first step it cannot make; a shortcut is only shown possible if the climb got past it.
        past = done or (failed is not None and failed != shortcut)
        skipped += past
        print(f"seed {seed}, step-down {which}: from the run's end straight to the ledge, {shortcut.up:+d} rows, "
              f"{shortcut.columns} columns: {'SKIPPED' if past else 'not skipped'}")
    print(f"\n{skipped} of {len(results)} step-downs could be skipped by the checker")


if __name__ == "__main__":
    main()
