"""Measures combat/evasion behavior (shoot, move toward/away, wait, jump) when an enemy is within 48 px.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.near_enemy RUN [copy=model] [each=25] [seed=100]

The copy plays one attempt at each of the first EACH levels of each kind of test-1, from the level's start, with
the game's enemies on (as measure.py's enemies=on), its buttons sampled from its preferences, seeded. A moment
counts as "near" when an enemy (not a heart) is within NEAR pixels across and down of Pit after a choice. For
each near moment it records what the choice was:

    shoot       fire pressed
    toward      pressing left or right towards the nearest enemy
    away        pressing left or right away from it
    still       neither left nor right
    jump        jump pressed

and what came of it in the next second (15 choices): whether he lost health, and whether an enemy was killed
(the score went up). It prints how often each choice was made near an enemy, and how often each was followed by
a hit and by a kill. An experiment measurement: it sets no floor, and nothing here is a result.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

NEAR = 48           # pixels across and down
AFTER = 15          # choices in a second
SEED = 100


def classify(action, across):
    """What a choice was, near an enemy `across` pixels to his right (negative: to his left). Buttons as the gym
    sends them: sideways 0 none, 1 left, 2 right; then up or down, jump, shoot."""
    sideways, _, jump, shoot = (int(part) for part in action)
    side = 0 if sideways == 0 else (-1 if sideways == 1 else 1)
    return {"shoot": bool(shoot), "jump": bool(jump), "still": side == 0,
            "toward": side != 0 and np.sign(across) == side, "away": side != 0 and np.sign(across) == -side}


def main():
    from stable_baselines3 import PPO

    from experiments.runs import find_run
    from experiments.train_gym.env import GymEnv
    from experiments.train_gym.measure import KINDS
    from experiments.train_screen import enemy_list
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    run = find_run(words[0])
    copy = options.get("copy", "model")
    each, seed = int(options.get("each", 25)), int(options.get("seed", SEED))
    saved = yaml.safe_load((run / "config.yaml").read_text())
    config = dict(saved, pool="test-1", kinds={kind: 1 for kind in KINDS}, starts=dict(saved["starts"], true_start_share=1.0))
    env = GymEnv(config)
    model = PPO.load(run / copy, device="cpu")
    model.set_random_seed(seed)
    moments = []   # (choice made: dict of flags, index of the step) per near moment, per attempt
    for kind in KINDS:
        for line in env.pool[kind][:each]:
            observation, _ = env.reset(seed=seed, options={"kind": kind, "seed": line["seed"], "start": 0, "enemies": True})
            steps = []   # per step: (near choice or None, health lost this step, killed this step)
            while True:
                action, _ = model.predict(observation, deterministic=False)
                found = {base: value for base, value in enemy_list.enemies(enemy_list.ram(env.emulator)).items()
                         if value[0] != enemy_list.HEART}
                near = [value for value in found.values() if abs(value[1]) <= NEAR and abs(value[2]) <= NEAR]
                health, kills = env.reading.health, env.kills
                observation, _, ended, cut_off, _ = env.step(action)
                choice = None
                if near:
                    nearest = min(near, key=lambda value: max(abs(value[1]), abs(value[2])))
                    choice = classify(action, nearest[1])
                steps.append((choice, max(0, health - env.reading.health), env.kills > kills))
                if ended or cut_off:
                    break
            for index, (choice, _, _) in enumerate(steps):
                if choice is not None:
                    window = steps[index:index + AFTER]
                    moments.append((choice, any(lost for _, lost, _ in window), any(killed for _, _, killed in window)))
    env.close()
    print(f"\n{run.name} {copy}: {len(moments)} near moments (an enemy within {NEAR} pixels) over test-1 with enemies on")
    print(f"{'choice':>8}  {'share of near moments':>21}  {'hit within a second':>19}  {'a kill within a second':>22}")
    for name in ("shoot", "toward", "away", "still", "jump"):
        some = [moment for moment in moments if moment[0][name]]
        share = len(some) / max(1, len(moments))
        hit = sum(moment[1] for moment in some) / max(1, len(some))
        kill = sum(moment[2] for moment in some) / max(1, len(some))
        print(f"{name:>8}  {share:>21.0%}  {hit:>19.0%}  {kill:>22.0%}")
    print(f"{'all':>8}  {1:>21.0%}  {sum(m[1] for m in moments) / max(1, len(moments)):>19.0%}  {sum(m[2] for m in moments) / max(1, len(moments)):>22.0%}")


if __name__ == "__main__":
    main()
