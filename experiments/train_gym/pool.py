"""Makes and proves a fresh pool of gym levels, from seeds no earlier pool has used.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.pool NAME HOW_MANY [KIND ...] [checkers=N]

For each KIND (all seven if none is named) it takes the next HOW_MANY seeds
nobody has taken, makes each level, and proves it with gym_prove.py: Pit is
taken through it unhurt to the door and the buttons are played back twice
(D-027, D-028). The proven ones are written to
experiments/train_gym/pools/NAME/KIND.jsonl, which git ignores: they are made
again from the seeds. A level that is not proven is left out.

Pools are generated on demand with non-overlapping seeds tracked in
experiments/train_gym/seeds_used.yaml to prevent memorization.
The seeds are written down before any proving starts, so a batch that is
stopped half-way still never gives its seeds to another. train.py writes down
every run that trained on a pool. A pool made for training may be used by
more than one run, each starting as a fresh player; a
pool kept for checks or for testing is never trained on.

Nothing learns here. It is a tool and never a result (D-003, D-006).
"""

import json
import multiprocessing
import sys
import time
from datetime import date
from itertools import groupby
from pathlib import Path

import yaml

HERE = Path(__file__).parent
POOLS = HERE / "pools"
LEDGER = HERE / "seeds_used.yaml"
FOR_CHECKS, FOR_TRAINING, FOR_TESTING = "checks", "training", "testing"


def pool_names(setting):
    """The pools a run's `pool` setting names: one name, or several joined by "+" (from experiment 019 on, so that a
    run can train on 016's levels and new kinds together). Each kind is taken from the first pool that has it."""
    return [name for name in str(setting).split("+") if name]


def kinds_in(setting):
    """The kinds of level the pools hold, each once, in the order the pools are named."""
    kinds = []
    for name in pool_names(setting):
        kinds += [path.stem for path in sorted((POOLS / name).glob("*.jsonl")) if path.stem not in kinds]
    return kinds


def read_ledger(path=LEDGER):
    return yaml.safe_load(Path(path).read_text()) if Path(path).exists() else {"pools": []}


def ledger_problems(ledger):
    """Every way the record breaks its promise: a name used twice, or a seed of one kind given to two pools."""
    problems, names, taken = [], set(), {}
    for pool in ledger["pools"]:
        if pool["name"] in names:
            problems.append(f"the name '{pool['name']}' is used by more than one pool")
        names.add(pool["name"])
        for kind, (first, count) in pool["seeds"].items():
            for seed in range(first, first + count):
                if seed in taken.setdefault(kind, {}):
                    problems.append(f"{kind} seed {seed} is in both '{taken[kind][seed]}' and '{pool['name']}'")
                    break
                taken[kind][seed] = pool["name"]
    return problems


def take_seeds(ledger, name, how_many, kinds, used_for=FOR_TRAINING, today=None):
    """Add a pool to the record, with the next free seeds of each kind. Gives {kind: (first seed, how many)}."""
    if any(pool["name"] == name for pool in ledger["pools"]):
        raise SystemExit(f"there is already a pool called '{name}'; give this one a new name")
    seeds = {}
    for kind in kinds:
        ends = [pool["seeds"][kind][0] + pool["seeds"][kind][1] for pool in ledger["pools"] if kind in pool["seeds"]]
        seeds[kind] = [max(ends, default=0), how_many]
    ledger["pools"].append({"name": name, "made": str(today or date.today()), "for": used_for, "seeds": seeds, "used_by": None})
    return seeds


def runs_that_used(pool):
    """Every run that trained on a pool, in order. The record once held one name or none; it now holds a list."""
    used = pool.get("used_by")
    return [] if not used else [used] if isinstance(used, str) else list(used)


def claim_for_run(ledger, name, run):
    """Write down that a training run is using a pool. Refuses a pool kept for checks or for testing.

    A training pool may be reused across independent fresh runs; each run is recorded in the ledger.
    """
    found = [pool for pool in ledger["pools"] if pool["name"] == name]
    if not found:
        raise SystemExit(f"no pool called '{name}' is written down in {LEDGER.name}; make one with experiments.train_gym.pool")
    pool = found[0]
    if pool["for"] != FOR_TRAINING:
        raise SystemExit(f"the pool '{name}' is kept for {pool['for']} and is never trained on")
    pool["used_by"] = runs_that_used(pool) + [run]


def claim_pools(ledger, setting, run):
    """claim_for_run for each pool a run's setting names ("a+b"): refused if any one is kept for checks or testing."""
    for name in pool_names(setting):
        claim_for_run(ledger, name, run)


def write_ledger(ledger, path=LEDGER):
    problems = ledger_problems(ledger)
    if problems:
        raise SystemExit("the record of seeds would be wrong: " + "; ".join(problems))
    header = ("# Which seeds every pool of gym levels took, and which training runs used it. Written by\n"
              "# experiments/train_gym/pool.py and train.py; do not edit by hand. Each kind's seeds are\n"
              "# [first seed, how many]. A pool \"for: checks\" or \"for: testing\" is never trained on.\n")
    Path(path).write_text(header + yaml.safe_dump(ledger, sort_keys=False))


def _start_checker():
    global climber
    from experiments.fake_levels.prove import Climber
    climber = Climber()


def _prove(task):
    """One level, in a checker's own process. Gives (kind, seed, the pool line or None, how many drops it has)."""
    from experiments.fake_levels import gym_maker, gym_prove
    kind, seed = task
    try:
        level = gym_maker.make_level(kind, seed)
    except ValueError:
        return kind, seed, None, 0
    pressed, _ = gym_prove.prove(climber, level)
    if pressed is None:
        return kind, seed, None, 0
    runs = [[list(buttons), len(list(frames))] for buttons, frames in groupby(pressed)]
    line = {"kind": kind, "seed": seed, "layout": gym_prove.fingerprint(level), "frames": len(pressed), "pressed": runs}
    return kind, seed, line, sum(step.kind == gym_maker.DROP for step in level.steps)


def main():
    from experiments.fake_levels import gym_maker
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    name, how_many, kinds = words[0], int(words[1]), words[2:] or list(gym_maker.RECIPES)
    used_for = options.get("for", FOR_TRAINING)
    ledger = read_ledger()
    seeds = take_seeds(ledger, name, how_many, kinds, used_for)
    write_ledger(ledger)   # before any proving: these seeds are spent, whatever happens next
    out = POOLS / name
    out.mkdir(parents=True)
    tasks = [(kind, seed) for kind, (first, count) in seeds.items() for seed in range(first, first + count)]
    began, proven, drops = time.time(), {kind: 0 for kind in kinds}, {kind: 0 for kind in kinds}
    lines = {kind: [] for kind in kinds}
    with multiprocessing.get_context("spawn").Pool(int(options.get("checkers", 6)), _start_checker) as checkers:
        for done, (kind, seed, line, level_drops) in enumerate(checkers.imap_unordered(_prove, tasks), 1):
            if line:
                lines[kind].append(line)
                proven[kind] += 1
                drops[kind] += level_drops
            if done % 50 == 0 or done == len(tasks):
                print(f"{done} of {len(tasks)} levels tried, {sum(proven.values())} proven, {(time.time() - began) / 60:.1f} minutes", flush=True)
    for kind in kinds:
        with open(out / f"{kind}.jsonl", "w") as file:
            for line in sorted(lines[kind], key=lambda line: line["seed"]):
                file.write(json.dumps(line) + "\n")
        first, count = seeds[kind]
        print(f"{kind}: seeds {first} to {first + count - 1}: {proven[kind]} of {count} proven, with {drops[kind]} drops through a thin floor between them")
    print(f"pool '{name}' ({used_for}): {sum(proven.values())} levels in {out}, in {(time.time() - began) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
