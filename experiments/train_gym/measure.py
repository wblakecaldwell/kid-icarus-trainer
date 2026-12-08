"""Measures gym players the same way every time, on levels kept for testing.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.measure RUN [pool=test-1] [each=50] [copies=all] [also=POOL] [seed=100] [only=MINUTES,...] [out=FILE] [enemies=on]

RUN is a run's number or name. With copies=all every saved copy of the player
in the run's folder is measured (model_at_N_minutes and the final model), one
process each; otherwise only the final model. Each copy plays one attempt at
each of the first EACH proven levels of every kind in the pool named (or pools, "a+b"), always
from the level's own start, with its buttons sampled from its preferences;
the random choices are seeded the same for every copy (seed 100 unless told
otherwise), so the same copy always gets the same score. Another seed shows
how much a score moves by chance. only= measures just the copies saved at
those minutes ("end" for the final model). With also=POOL the same is done on a second
pool, normally the one the run trained on, to compare known levels with new.

The test pool is made by pool.py with for=testing, so train.py will never
train on it. Prints a table for each pool: for each copy and each kind, how
many of the levels it got through, and whether that meets the pass mark of 8
in 10 (docs/gym.md, "Two bars"; with no enemies, getting through and getting
through clean are the same). Writes every attempt to measure-POOL.csv in the
run's folder, or to FILE in it when out= is given, so that a repeat leaves the
first measurement's file alone. An experiment measurement, not the evaluation harness: it sets
no floor, and nothing here is a result.
"""

import csv
import multiprocessing
import re
import sys
from pathlib import Path

import yaml

KINDS = ("flat", "wide-short", "flat-stretches", "mixed-jumps", "long-jumps", "thin-floors", "everything")
PASS_MARK = 0.8
SEED = 100
COLUMNS = ["copy", "minutes", "kind", "seed", "ended", "reached", "floors", "steps", "at_last_floor_not_in",
           "health_lost", "kills"]


def minutes_of(path):
    found = re.search(r"model_at_(\d+)_minutes", path.name)
    return int(found.group(1)) if found else None


def play(task):
    """One copy of the player, one attempt at each level, in its own process. Gives one row per attempt."""
    import torch
    from stable_baselines3 import PPO

    from experiments.train_gym.env import GymEnv
    torch.set_num_threads(1)
    from experiments.train_gym.pool import kinds_in
    run, model_path, pool, each, seed, enemies = task
    saved = yaml.safe_load((Path(run) / "config.yaml").read_text())
    kinds = [kind for kind in KINDS if kind in kinds_in(pool)] + [kind for kind in kinds_in(pool) if kind not in KINDS]
    # Measured as every run is, carrying on after a hit, even for a run that trained with end_at_first_hit (experiment 026)
    config = dict(saved, pool=pool, kinds={kind: 1 for kind in kinds}, starts=dict(saved["starts"], true_start_share=1.0),
                  reward=dict(saved["reward"], end_at_first_hit=False))
    env = GymEnv(config)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(seed)
    minutes = minutes_of(Path(model_path))
    rows = []
    for kind in kinds:
        for line in env.pool[kind][:each]:
            observation, _ = env.reset(seed=seed, options={"kind": kind, "seed": line["seed"], "start": 0, "enemies": enemies})
            while True:
                action, _ = model.predict(observation, deterministic=False)
                observation, _, ended, cut_off, info = env.step(action)
                if ended or cut_off:
                    summary = info["episode_summary"]
                    last = summary["floors"] - 1
                    rows.append([Path(model_path).stem, minutes if minutes is not None else "end", kind, line["seed"], summary["ended"],
                                 summary["reached"], summary["floors"], summary["steps"],
                                 int(summary["reached"] == last and summary["ended"] != "door"),
                                 summary["health_lost"], summary.get("kills", 0)])
                    break
    env.close()
    return rows


def table(pool, rows, each):
    copies = sorted({row[0] for row in rows}, key=lambda name: (minutes_of(Path(name)) is None, minutes_of(Path(name)) or 0))
    kinds = [kind for kind in KINDS if any(row[2] == kind for row in rows)] + sorted({row[2] for row in rows} - set(KINDS))
    print(f"\npool '{pool}': through the door, of {each} levels of each kind, one attempt each from the level's start (* meets the pass mark of 8 in 10)")
    print(f"{'copy':>26}  {'all':>5}  " + "  ".join(f"{kind[:10]:>10}" for kind in kinds) + "   reached last floor, did not go in")
    for copy in copies:
        mine = [row for row in rows if row[0] == copy]
        cells = []
        for kind in kinds:
            some = [row for row in mine if row[2] == kind]
            done = sum(row[4] == "door" for row in some)
            cells.append(f"{done:>3}/{len(some):<3}{'*' if some and done / len(some) >= PASS_MARK else ' '}  ")
        total = sum(row[4] == "door" for row in mine) / len(mine)
        print(f"{copy:>26}  {total:5.0%}  " + "  ".join(f"{cell:>10}" for cell in cells) + f"   {sum(row[8] for row in mine)}"
              + f"   hurt {sum(row[9] > 0 for row in mine)}, killed by enemies {sum(row[4] == 'hurt' for row in mine)}, kills {sum(row[10] for row in mine)}")


def main():
    from experiments.runs import find_run
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    run = find_run(words[0])
    each = int(options.get("each", 50))
    if options.get("copies", "all") == "all":
        models = sorted(run.glob("model_at_*_minutes.zip"), key=minutes_of) + [run / "model.zip"]
    else:
        models = [run / "model.zip"]
    if "only" in options:
        wanted = options["only"].split(",")
        models = [model for model in models if str(minutes_of(model) if minutes_of(model) is not None else "end") in wanted]
    seed = int(options.get("seed", SEED))
    for pool in [options.get("pool", "test-1")] + ([options["also"]] if "also" in options else []):
        enemies = options.get("enemies", "off") == "on"   # the game's enemies switched on in every level (log run 101)
        tasks = [(str(run), str(model), pool, each, seed, enemies) for model in models]
        with multiprocessing.get_context("spawn").Pool(min(len(tasks), 16)) as workers:
            rows = [row for part in workers.map(play, tasks) for row in part]
        name = pool + ("-enemies" if enemies else "")
        out = run / (options.get("out") or (f"measure-{name}.csv" if seed == SEED else f"measure-{name}-seed-{seed}.csv"))
        with open(out, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        table(pool, rows, each)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
