"""Measures a screen-trained player the same way every time.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.evaluate RUN_NAME [ATTEMPTS] [MODEL_FILE_NAME]

Plays ATTEMPTS attempts (default 20) from the very start of stage 1 with no
drills, then the same number from the bank's saved positions as they were
saved. Buttons are sampled from the player's preferences (seed 100). Prints
how far it climbed, how often it cleared a stage or died, how each attempt
ended (a fall, death by enemy hits, cut off), hits taken, and harps touched. An experiment
measurement, not the evaluation harness: it sets no floor.
"""

import sys
from pathlib import Path

import yaml
from stable_baselines3 import PPO

from experiments.runs import find_run
from experiments.train_screen.env import ScreenEnv

HERE = Path(__file__).parent


def attempts(env, model, count):
    out = []
    for i in range(count):
        observation, _ = env.reset(seed=100 + i)
        while True:
            action, _ = model.predict(observation, deterministic=False)
            observation, _, ended, stopped, info = env.step(action)
            if ended or stopped:
                out.append(info["episode_summary"])
                break
    return out


def describe(label, results):
    climbs = sorted(e["climbed"] for e in results)
    for stage in sorted({e["stage"] for e in results}):
        some = [e for e in results if e["stage"] == stage]
        print(f"{label}, stage {stage}: {len(some)} attempts, cleared {sum(e['cleared'] for e in some)}, "
              f"died {sum(e['died'] for e in some)}, middle climb "
              f"{sorted(e['climbed'] for e in some)[len(some) // 2]} pixels, best {max(e['climbed'] for e in some)}")
    print(f"{label}, all: average climb {sum(climbs) / len(climbs):.0f} pixels")
    if "fell" not in results[0]:
        return
    falls = [e for e in results if e["fell"]]
    enemies = [e for e in results if e["died"] and not e["fell"]]
    print(f"{label}, how attempts ended: {len(falls)} falls, {len(enemies)} deaths by enemy hits, "
          f"{sum(e['stalled'] for e in results)} cut off for no progress, {sum(e['cleared'] for e in results)} cleared")
    print(f"{label}, falls at (pixels above the stage's start): {sorted(e['ended_at'] for e in falls)}")
    print(f"{label}, enemy deaths at: {sorted(e['ended_at'] for e in enemies)}")
    print(f"{label}, hits taken per attempt: {sum(e['hits'] for e in results) / len(results):.1f}; "
          f"attempts that touched the harp: {sum(e['harps'] > 0 for e in results)}; "
          f"hammers picked up: {sum(e['hammers'] for e in results)}"
          + (f"; drops through a floor by crouching, per attempt: "
             f"{sum(e['drops'] for e in results) / len(results):.1f}" if "drops" in results[0] else ""))


def main():
    run = find_run(sys.argv[1])  # a run's number, or its name
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    config = yaml.safe_load((run / "config.yaml").read_text())
    model = PPO.load(run / (sys.argv[3] if len(sys.argv) > 3 else "model"), device="cpu")
    model.set_random_seed(100)
    config["starts"]["random_health_share"] = 0.0
    bank = config["starts"]["bank"]
    config["starts"]["bank"] = ""
    env = ScreenEnv(config)
    describe("from the start of stage 1", attempts(env, model, count))
    env.close()
    config["starts"]["bank"], config["starts"]["stage_start_share"] = bank, 0.0
    env = ScreenEnv(config)
    describe("from saved positions", attempts(env, model, count))
    env.close()


if __name__ == "__main__":
    main()
