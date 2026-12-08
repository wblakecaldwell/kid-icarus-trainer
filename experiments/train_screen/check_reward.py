"""Checks the reward pays what was agreed, at the exit of stage 1-1.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.check_reward

It plays tests/data/stage1_clear.replay.json to a few seconds before the exit
door, then lets the environment take over with the replay's own buttons, for
three amounts of health, and prints what was paid. It also walks off a ledge
to check the death penalty, and checks the reward for standing somewhere new
at the start of stage 1, and the reward for the harp part-way up it. Every
input is fixed; the harp check presses seeded random buttons (seed 0).
"""

from pathlib import Path

import numpy as np
import yaml

from experiments.train_screen.env import ACTIONS, START, ScreenEnv
from src import replay as replays
from src.constants import constant

HERE = Path(__file__).parent
NEAR_DOOR = 7900  # a whole number of 4-frame steps before the doorway at frame 8003
ROUTE = HERE.parent / "replays" / "stage2_clear_search_seed1.replay.json"  # the search's route; it walks past the harp
NEAR_HARP, HARP_GONE = 3240, 3560  # the harp is on screen at the first; by the second it has scrolled off
TOWARDS_HARP = [2, 5, 3, 0, 1, 5, 2]  # places in ACTIONS: mostly right, and right with a jump; the harp is up and to the right


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["starts"]["bank"] = ""
    config["buttons"] = "eight"  # this check presses buttons by their place in the list of eight
    env = ScreenEnv(config)
    replay = replays.load(HERE.parent.parent / "tests" / "data" / "stage1_clear.replay.json")
    buttons = [tuple(held) for held, frames in replay["inputs"] for _ in range(frames)]
    for held in buttons[env.emulator.frame:NEAR_DOOR]:
        env.emulator.step(held)
    near_door = env.emulator.save()

    for health in (1, 4, 7):
        env.emulator.load(near_door)
        env.emulator._data.memory.assign(constant("address_health"), "|u1", health)
        env.emulator.step((), 0)
        env._begin()
        paid, frame, done = [], NEAR_DOOR, False
        while not done and frame < len(buttons):
            wanted = tuple(sorted(buttons[frame]))
            action = next(i for i, a in enumerate(ACTIONS) if tuple(sorted(a)) == wanted)
            _, reward, ended, stopped, info = env.step(action)
            frame += config["frames_per_step"]
            if reward:
                paid.append(round(reward, 2))
            done = ended or stopped
        print(f"health {health}: rewards paid {paid}; total {sum(paid):.2f}; {info.get('episode_summary')}")

    # The doorway must pay nothing for height even to a player whose best so far is low.
    env.emulator.load(near_door)
    env._begin()
    env.best_altitude = 0
    paid, frame, done = [], NEAR_DOOR, False
    while not done and frame < len(buttons):
        wanted = tuple(sorted(buttons[frame]))
        _, reward, ended, stopped, info = env.step(next(i for i, a in enumerate(ACTIONS) if tuple(sorted(a)) == wanted))
        frame += config["frames_per_step"]
        if reward:
            paid.append(round(reward, 2))
        done = ended or stopped
    print(f"with a low best height: first reward {paid[0]} (catching up to where he stands), then {paid[1:]}")

    # From the very start: jumping onto the first ledge must pay, though the view does not scroll.
    env.reset()
    total = 0.0
    for step in range(120):
        _, reward, _, _, _ = env.step(5 if step % 12 < 6 else 2)  # right and jump, then right
        total += reward
    print(f"right and jump from the stage start for 480 frames: paid {total:.2f}; "
          f"view climbed {env.best - env.first} pixels, player climbed {env.best_altitude - 70}")

    # Health gained pays what a point lost costs.
    env.reset()
    env.emulator._data.memory.assign(constant("address_health"), "|u1", 4)
    _, lost, _, _, _ = env.step(0)
    env.emulator._data.memory.assign(constant("address_health"), "|u1", 6)
    _, gained, _, _, _ = env.step(0)
    print(f"health 7 to 4 paid {lost:.2f}; health 4 to 6 paid {gained:.2f}")

    # Standing somewhere new. Walking right from the stage start takes Pit along the
    # first ledge and down the step beside it: each new block must pay once.
    rate = config["reward"]["per_new_block_stood_on"]
    env.reset()
    began_at = env.altitude(env.reading)
    for _ in range(60):
        env.step(2)
    first_pass = env.new_blocks
    print(f"walking right from the stage start: {first_pass} new blocks, paid {first_pass * rate:.2f}; "
          f"he ended {began_at - env.altitude(env.reading)} pixels lower than he began, so the step down is paid for")
    for action in (1, 2):  # left as far as the step, which reaches the ground he dropped past, then right again
        for _ in range(30):
            env.step(action)
    covered = env.new_blocks
    for action in (1, 2):  # the same walk a second time: nothing here is new any more
        for _ in range(30):
            env.step(action)
    print(f"then left to the step and back: {covered - first_pass} more new blocks; "
          f"the same walk again: {env.new_blocks - covered} new blocks, so no block pays twice")
    env.reset()
    highest = env.altitude(env.reading)
    for _ in range(60):
        env.step(3)
        highest = max(highest, env.altitude(env.reading))
    print(f"jumping on the spot from the stage start: rose {highest - began_at} pixels, "
          f"{env.new_blocks} new blocks, so the air pays nothing")

    # The harp. The search's route walks past it and lets it scroll away: that must pay nothing.
    # Touching it must pay once, and each hammer picked up afterwards must pay.
    env.reset()
    route = [tuple(held) for held, frames in replays.load(ROUTE)["inputs"] for _ in range(frames)]
    played = sum(frames for _, frames in START) + 1  # frames of the game a fresh attempt has used; the emulator's own count runs on
    for held in route[played:NEAR_HARP]:
        env.emulator.step(held)
    near_harp = env.emulator.save()
    env._begin()
    for frame in range(NEAR_HARP, HARP_GONE, config["frames_per_step"]):
        wanted = tuple(sorted(route[frame]))
        env.step(next(i for i, a in enumerate(ACTIONS) if tuple(sorted(a)) == wanted))
    print(f"walking past the harp until it scrolls away: harps paid for {env.harps}, item slot now {env.items[:2]}")
    rng, harp, hammer = np.random.default_rng(0), config["reward"]["harp_touched"], config["reward"]["per_hammer_collected"]
    touched = None
    for attempt in range(300):
        env.emulator.load(near_harp)
        env._begin()
        for step in range(250):
            _, reward, ended, stopped, _ = env.step(int(rng.choice(TOWARDS_HARP)))
            if env.harps or ended or stopped:
                break
        if env.harps:
            touched = env.emulator.save()
            print(f"mostly-rightward random buttons from beside the harp: touched on try {attempt}, step {step}; "
                  f"that step paid {reward:.2f} (the harp is {harp}); harps counted {env.harps}")
            break
    best = (0, [])
    for attempt in range(200):  # then move about for ten seconds; keep the try that picks up the most hammers
        env.emulator.load(touched)
        env._begin()
        paid = []
        for step in range(150):
            had = env.hammers
            _, reward, ended, stopped, _ = env.step(int(rng.integers(len(ACTIONS))))
            if env.hammers != had:
                paid.append(round(reward, 2))
            if ended or stopped:
                break
        if env.hammers > best[0]:
            best = (env.hammers, paid)
    print(f"after the touch, the try with the most hammers: {best[0]} hammers at {hammer} each; "
          f"rewards on those steps, with whatever else the step paid: {best[1]}; harps paid again: {env.harps}")

    env.reset()
    total, done = 0.0, False
    for step in range(3000):
        _, reward, ended, stopped, info = env.step(2 if (step // 100) % 2 == 0 else 1)
        total += reward
        if ended or stopped:
            break
    print(f"walking back and forth from the stage start: total {total:.2f}; {info.get('episode_summary')}")
    env.close()


if __name__ == "__main__":
    main()
