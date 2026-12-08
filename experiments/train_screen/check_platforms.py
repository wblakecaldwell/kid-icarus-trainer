"""Checks the reward for landing on a platform Pit has not stood on before.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.check_platforms

With the reward set to 1.0, it prints what is paid for: walking along the
first platform of stage 1; walking off its end onto the one below; hopping
along it; jumping on the spot; the search's route across the pillars about
three-quarters of the way up stage 1; and crouching through a thin floor
onto a platform below, which must not pay. The last needs the bank of saved
positions, which only this Mac has. No seed; every input is fixed.
"""

import pickle
from pathlib import Path

import yaml

from experiments.train_screen.env import START, START_ALTITUDE, ScreenEnv
from src import replay as replays
from src import state as states

HERE = Path(__file__).parent
ROUTE = HERE.parent.parent / "tests" / "data" / "stage1_clear.replay.json"
PILLARS = (5440, 5840)  # the frames of the route in which it crosses the pillars
RIGHT, JUMP, RIGHT_JUMP, NOTHING, CROUCH = (2, 0, 0, 0), (0, 0, 1, 0), (2, 0, 1, 0), (0, 0, 0, 0), (0, 2, 0, 0)


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["starts"]["bank"], config["buttons"] = "", "full"
    config["reward"].update(per_new_platform=1.0, dropped_through_floor=-0.5)
    env = ScreenEnv(config)

    def play(name, choices, begin=None):
        if begin is None:
            env.reset()
        else:
            env.emulator.load(begin)
            env.emulator.step((), 1)
            env._begin()
        for choice in choices:
            _, _, ended, stopped, _ = env.step(choice)
            if ended or stopped:
                break
        print(f"{name}: new platforms paid for {env.platforms}, new blocks {env.new_blocks}, drops through a floor "
              f"{env.drops}; he ends {env.altitude(env.reading) - START_ALTITUDE} pixels above the stage's start")

    play("walking right along the first platform", [RIGHT] * 10)
    play("walking right off its end, onto the platform below, and on", [RIGHT] * 30)
    play("hopping right along the first platform", [RIGHT_JUMP, RIGHT_JUMP] + [NOTHING] * 4 + [RIGHT_JUMP, RIGHT_JUMP] + [NOTHING] * 4)
    play("jumping on the spot", [JUMP] * 3 + [NOTHING] * 12)

    route = [tuple(held) for held, frames in replays.load(ROUTE)["inputs"] for _ in range(frames)]
    env.reset()
    for held in route[sum(frames for _, frames in START) + 1:PILLARS[0]]:
        env.emulator.step(held)
    env._begin()
    for frame in range(PILLARS[0], PILLARS[1], config["frames_per_step"]):
        held = set(route[frame])
        env.step((1 if "LEFT" in held else 2 if "RIGHT" in held else 0, 1 if "UP" in held else 2 if "DOWN" in held else 0,
                  int("A" in held), int("B" in held)))
    print(f"the search's route across the pillars: new platforms paid for {env.platforms}, new blocks {env.new_blocks}; "
          f"he ends {env.reading.x} across, {env.altitude(env.reading) - START_ALTITUDE} pixels up")

    bank = HERE / "runs" / "bank.pkl"
    if bank.exists():
        for snapshot in pickle.load(open(bank, "rb")):
            env.emulator.load(snapshot)
            begin = states.read(env.emulator)
            env.emulator.step((), 120)  # long enough to be sure he is at rest and not sliding off something
            still = states.read(env.emulator)
            env.emulator.load(snapshot)
            env.emulator.step(("DOWN",), 90)
            after = states.read(env.emulator)
            if (begin.status == states.PLAYING and (still.x, still.y) == (begin.x, begin.y) and after.status == states.PLAYING
                    and begin.y + 20 < after.y < 230):
                play("crouching through a thin floor onto a platform below", [NOTHING] * 3 + [CROUCH] * 6 + [NOTHING] * 25, begin=snapshot)
                break
    env.close()


if __name__ == "__main__":
    main()
