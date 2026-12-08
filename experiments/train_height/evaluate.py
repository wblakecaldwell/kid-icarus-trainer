"""Measures a trained player the same way every time: climbs from the stage start.

Run from the repository root:
    venv/bin/python -m experiments.train_height.evaluate RUN_NAME [EPISODES] [SNAPSHOT_FILE]

With SNAPSHOT_FILE, attempts start from the saved positions in it instead of
the stage start, the same positions in the same order for every run, and a
player pressing random buttons is measured alongside for comparison.

Plays EPISODES attempts (default 20) from the start of stage 1-1, choosing
buttons by sampling from the player's preferences (seed 100), and one more
taking its single favourite button every time. Prints how high each climbed.
An experiment measurement, not the evaluation harness: it sets no floor.
"""

import sys
from pathlib import Path

import yaml
from stable_baselines3 import PPO

from experiments.runs import find_run
from experiments.train_height.env import ClimbEnv

HERE = Path(__file__).parent


def attempt(env, model, deterministic, seed):
    observation, _ = env.reset(seed=seed, options=None)
    while True:
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, _, died, stopped, info = env.step(int(action))
        if died or stopped:
            return info["episode_summary"]


def main():
    run = find_run(sys.argv[1])  # a run's number, or its name
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    config = yaml.safe_load((run / "config.yaml").read_text())
    bank = sys.argv[3] if len(sys.argv) > 3 else ""
    config["snapshots"], config["stage_start_share"] = bank, 0.0
    model = PPO.load(run / "model", device="cpu")
    model.set_random_seed(100)
    env = ClimbEnv(config)
    sampled = [attempt(env, model, False, 100 + i) for i in range(episodes)]
    favourite = attempt(env, model, True, 0)
    if bank:
        import numpy as np

        def random_attempt(seed):
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            while True:
                _, _, died, stopped, info = env.step(int(rng.integers(env.action_space.n)))
                if died or stopped:
                    return info["episode_summary"]

        chance = sorted(random_attempt(100 + i)["climbed"] for i in range(episodes))
        print(f"random buttons from the same {episodes} saved positions: average climb "
              f"{sum(chance) / len(chance):.0f} pixels, middle {chance[len(chance) // 2]}, best {chance[-1]}")
    env.close()
    climbs = sorted(e["climbed"] for e in sampled)
    print(f"{sys.argv[1]}: {episodes} sampled attempts from {'saved positions' if bank else 'the stage start'}: "
          f"average climb {sum(climbs) / len(climbs):.0f} pixels, middle {climbs[len(climbs) // 2]}, "
          f"best {climbs[-1]}, died in {sum(e['died'] for e in sampled)}; "
          f"favourite-button attempt climbed {favourite['climbed']}")


if __name__ == "__main__":
    main()
