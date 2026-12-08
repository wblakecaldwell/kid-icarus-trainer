"""Works out every start of a pool's levels in advance, so that training does not wait for them.

Run from the repository root, after pool.py and before training:
    venv/bin/python -m experiments.train_gym.ready POOL_NAME [workers=N] [check]

"check" only runs the check below, on a pool that already has its starts.

Why: training steps all its game processes together, and waits for the slowest
on every step. Making a start the slow way (writing the level in, 315 frames
of lead-in, and for a part-way start playing the proof on to a later floor)
held them all up: 14 processes made 16,300 frames of play a second each on
their own, and 2,300 together (experiments/log.md run 57).

For each level it saves the game one frame before the lead-in ends, and the
moment the proof first brings Pit onto each later floor, found by the same
code the environment uses (env.arrivals). They go in
experiments/train_gym/pools/POOL_NAME/ready/, which git ignores, with
index.json saying where each is. The environment uses them when they are
there; `starts.ready_made: false` in config.yaml turns them off.

It then checks itself: for some levels of each kind, every start is made
both ways, and the game must be in exactly the same state (the emulator's
fingerprint) with the same floor and frame. It stops with an error if not.
"""

import json
import multiprocessing
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent
CHUNK = 100            # levels to a file
CHECKED_OF_EACH_KIND = 6


def _work(task):
    """One file of ready-made starts, in its own process. Gives the index entries for its levels."""
    from experiments.fake_levels import gym_maker, level as levels
    from experiments.train_gym.env import LEAD_IN, arrivals, proven_level
    from src import state as states
    from src.emulator import Emulator
    folder, name, lines, settings, every = task
    emulator = Emulator()
    levels.to_layout(emulator)
    layout = emulator.save()
    index, blob = {}, bytearray()

    def keep(snapshot):
        blob.extend(snapshot)
        return [name, len(blob) - len(snapshot), len(snapshot)]

    for line in lines:
        level = proven_level(line)
        emulator.load(layout)
        levels.install(emulator, gym_maker.to_screens(level), keep_exit=False)
        emulator.step((), LEAD_IN - 1)
        entry = {"start": keep(emulator.save()), "floors": []}
        emulator.step(())
        for floor, frame in arrivals(emulator.step, lambda: states.read(emulator), level, line, settings, every):
            entry["floors"].append([floor, frame, keep(emulator.save())])
        index[f"{line['kind']}/{line['seed']}"] = entry
    (Path(folder) / name).write_bytes(bytes(blob))
    emulator.close()
    return index


def _check(task):
    """Make every start of some levels both ways, in one process. Gives a list of what differed."""
    from experiments.train_gym.env import GymEnv, proven_level
    config, lines = task
    wrong = []
    slow, fast = dict(config, starts=dict(config["starts"], ready_made=False)), dict(config, starts=dict(config["starts"], ready_made=True))
    env = GymEnv(fast)
    for line in lines:
        level = proven_level(line)
        for start in range(0, len(level.floors) - 1):
            ends = []
            for settings in (slow, fast):
                env.config = settings
                ready = env.ready_of.get(line["kind"])
                if settings is slow:
                    env.ready_of[line["kind"]] = None
                got = env._put_him_at(level, line, start)
                env.ready_of[line["kind"]] = ready
                ends.append((got, env.emulator.fingerprint()))
            if ends[0] != ends[1]:
                wrong.append(f"{line['kind']} seed {line['seed']} start {start}: slow {ends[0][0]}, ready-made {ends[1][0]}"
                             + ("" if ends[0][1] == ends[1][1] else ", and the game differs"))
    env.close()
    return len(lines), wrong


def _write(folder, pool, config, options):
    if (folder / "index.json").exists():
        raise SystemExit(f"{folder} already has ready-made starts")
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [(str(folder), f"{kind}-{first // CHUNK:03d}.bin", lines[first:first + CHUNK], config["reward"], config["frames_per_step"])
             for kind, lines in pool.items() for first in range(0, len(lines), CHUNK)]
    began, index = time.time(), {}
    with multiprocessing.get_context("spawn").Pool(int(options.get("workers", 16))) as workers:
        for done, part in enumerate(workers.imap_unordered(_work, tasks), 1):
            index.update(part)
            print(f"{done} of {len(tasks)} files, {len(index)} levels, {(time.time() - began) / 60:.1f} minutes", flush=True)
    (folder / "index.json").write_text(json.dumps(index))
    size = sum(path.stat().st_size for path in folder.glob("*.bin"))
    starts = sum(1 + len(entry["floors"]) for entry in index.values())
    print(f"ready-made starts for {len(index)} levels, {starts} starts, {size / 1e9:.2f} GB, in {(time.time() - began) / 60:.1f} minutes")


def main():
    from experiments.train_gym.env import read_pool
    from experiments.train_gym.pool import POOLS
    name = sys.argv[1]
    options = dict(word.split("=", 1) for word in sys.argv[2:] if "=" in word)
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["pool"] = name
    kinds = sorted(path.stem for path in (POOLS / name).glob("*.jsonl"))
    pool = read_pool(name, kinds)
    folder = POOLS / name / "ready"
    if "check" not in sys.argv[2:]:
        _write(folder, pool, config, options)
    # The check's environment opens this pool's kinds only: config.yaml's own mix names kinds a pool may not have,
    # and a check process that stops for that leaves the pool of processes waiting for ever.
    config["kinds"] = {kind: 1 for kind in kinds}
    checks = [(config, lines[:CHECKED_OF_EACH_KIND]) for lines in pool.values()]
    with multiprocessing.get_context("spawn").Pool(len(checks)) as workers:
        results = workers.map(_check, checks)
    wrong = [line for _, lines in results for line in lines]
    print(f"checked {sum(count for count, _ in results)} levels, every start made both ways: "
          + ("the same every time" if not wrong else f"{len(wrong)} differ"))
    for line in wrong[:20]:
        print("    " + line)
    if wrong:
        (folder / "index.json").rename(folder / "index.json.wrong")
        raise SystemExit("not used: the ready-made starts are not the same as the slow ones")


if __name__ == "__main__":
    main()
