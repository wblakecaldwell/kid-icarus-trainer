"""A gym player on the real stage 1 with its enemies switched off: is it the enemies, or the shape, that stops him?

Run from the repository root:
    venv/bin/python -m experiments.probes.stage1_no_enemies RUN [copy=model] [attempts=50] [seed=100]

Diagnostic comparing a checkpoint on Stage 1 with enemies enabled vs disabled to isolate
geometry stalls (such as overhead ledges) from enemy deaths. This plays the copy on stage 1 twice,
the same number of attempts and seed each time, as play_real does (attempts
from the very start, ended at a death or after 40 seconds with no new height):

- enemies on: the stage as the game has it, which must give play_real's
  numbers again;
- enemies off: the same layout, with the four tables that say which enemies
  appear on each screen set to 0 when the layout arrives, as the gym's levels
  have them (experiments/fake_levels/level.py; log run 48). The side-room doors
  are left as they are.

It prints, for each: the median and best height, how many attempts climb past
54 and 250 pixels, deaths, and how many attempts were hurt at all; and checks
that the stage's blocks are the same both times. Nothing learns, nothing is
filmed, nothing is judged.
"""

import sys

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.fake_levels import level as levels
from experiments.play_real import play, stage_env
from experiments.runs import find_run
from experiments.train_screen.env import START
from src.emulator import Emulator


def start_without_enemies():
    """The saved moment play begins, from power-on as START presses, with the enemy tables at 0."""
    emulator = Emulator()
    levels.to_layout(emulator)
    for table in levels.ENEMY_TABLES:
        levels._poke(emulator, table, [0] * levels.STAGE_LIST_ROOM)
    emulator.step((), levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES)
    assert emulator.frame == sum(frames for _, frames in START), "not the frame the stage environment starts at"
    saved = emulator.save()
    emulator.close()
    return saved


def run(saved, copy_path, how_many, seed, start=None):
    env, _ = stage_env(saved)
    if start is not None:
        env.start = start
    env.reset()
    blocks = env.blocks.copy() if getattr(env, "blocks", None) is not None else None
    model = PPO.load(copy_path, device="cpu")
    model.set_random_seed(seed)
    lowest, hurt = [], []
    step = env.step

    def watched(action):   # the lowest health of each attempt
        out = step(action)
        lowest[-1] = min(lowest[-1], env.reading.health)
        return out
    reset = env.reset

    def watched_reset(**options):
        out = reset(**options)
        lowest.append(env.reading.health)
        hurt.append(env.reading.health)   # health at the start, to compare with
        return out
    env.step, env.reset = watched, watched_reset
    attempts, _ = play(env, model, 0, how_many)
    env.close()
    heights = sorted(attempt["climbed"] for attempt in attempts)
    return {"median": heights[len(heights) // 2], "best": heights[-1],
            "past 54": sum(h > 54 for h in heights), "past 250": sum(h > 250 for h in heights),
            "deaths": sum(attempt["ended"] == "died" for attempt in attempts),
            "hurt": sum(low < began for low, began in zip(lowest, hurt)),
            "stops": sorted(attempt["climbed"] for attempt in attempts if attempt["ended"] != "died")}, blocks


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    folder = find_run(words[0])
    saved = yaml.safe_load((folder / "config.yaml").read_text())
    copy_path = folder / options.get("copy", "model")
    how_many, seed = int(options.get("attempts", 50)), int(options.get("seed", 100))
    start = start_without_enemies()
    on, blocks_on = run(saved, copy_path, how_many, seed)
    off, blocks_off = run(saved, copy_path, how_many, seed, start)
    if blocks_on is not None:
        print("the stage's blocks are the same both times:", bool(np.array_equal(blocks_on, blocks_off)))
    for name, result in (("enemies on", on), ("enemies off", off)):
        stops = result.pop("stops")
        print(f"{name:>12}: " + ", ".join(f"{key} {value}" for key, value in result.items()))
        print(f"{'':>12}  heights of the attempts that did not die: {stops}")


if __name__ == "__main__":
    main()
