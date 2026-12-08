"""Checks the full set of buttons: each of the 36 choices holds the buttons it should.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.check_buttons

First the list itself: 36 different combinations, never left with right or up
with down, never Start or Select. Then the game: from the start of stage 1,
after a few steps to the right, it prints how far each of nine choices moves
Pit across and how high he rises, to be read against what the buttons should do. No seed; every input is fixed.
"""

import itertools
from pathlib import Path

import yaml

from experiments.train_screen.env import FULL_CHOICES, ScreenEnv

HERE = Path(__file__).parent


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["starts"]["bank"], config["buttons"] = "", "full"
    env = ScreenEnv(config)
    choices = list(itertools.product(*(range(n) for n in FULL_CHOICES)))
    held = {choice: frozenset(env.held(choice)) for choice in choices}
    problems = []
    if len(set(held.values())) != 36:
        problems.append(f"{len(set(held.values()))} different combinations, not 36")
    for choice, buttons in held.items():
        sideways, up_or_down, jump, shoot = choice
        wanted = (set([(), ("LEFT",), ("RIGHT",)][sideways]) | set([(), ("UP",), ("DOWN",)][up_or_down])
                  | ({"A"} if jump else set()) | ({"B"} if shoot else set()))
        if buttons != wanted or not buttons <= {"LEFT", "RIGHT", "UP", "DOWN", "A", "B"}:
            problems.append(f"{choice} holds {sorted(buttons)}, wanted {sorted(wanted)}")
    print(f"the list: {len(choices)} choices, {len(set(held.values()))} different combinations; problems: {problems or 'none'}")
    print("the action the player is given:", env.action_space)

    def play(choice, steps=12):
        env.reset()
        for first in [(2, 0, 0, 0)] * 3 + [(0, 0, 0, 0)] * 5:  # a little to the right first, then still: at the very start a wall is on his left
            env.step(first)
        began, highest = env.reading, env.altitude(env.reading)
        for _ in range(steps):
            env.step(choice)
            highest = max(highest, env.altitude(env.reading))
        return env.reading.x - began.x, highest - env.altitude(began)

    for name, choice in (("nothing", (0, 0, 0, 0)), ("left", (1, 0, 0, 0)), ("right", (2, 0, 0, 0)),
                         ("jump", (0, 0, 1, 0)), ("crouch", (0, 2, 0, 0)), ("right and jump", (2, 0, 1, 0)),
                         ("right, jump and shoot", (2, 0, 1, 1)), ("crouch and right", (2, 2, 0, 0)),
                         ("aim up and shoot", (0, 1, 0, 1))):
        across, up = play(choice)
        print(f"  {name}: holds {sorted(env.held(choice))}; Pit moved {across} across and rose {up} at his highest")
    env.config["reward"]["per_choice_with_crouch"] = -0.002
    env.reset()
    for first in [(2, 0, 0, 0)] * 3 + [(0, 0, 0, 0)] * 5:
        env.step(first)
    paid = {name: env.step(choice)[1] for name, choice in (("nothing", (0, 0, 0, 0)), ("crouch", (0, 2, 0, 0)),
                                                             ("crouch and shoot", (0, 2, 0, 1)), ("aim up", (0, 1, 0, 0)))}
    print("with crouch costing 0.002 a choice, standing still, one choice pays:", paid)
    # Dropping through a floor by crouching. Needs the bank of saved positions, which only this Mac has.
    bank_file = HERE / "runs" / "bank.pkl"
    if bank_file.exists():
        import pickle
        from src import state as states
        env.config["reward"].update(per_choice_with_crouch=0.0, dropped_through_floor=-0.5)

        def from_here(snapshot, choices):
            env.emulator.load(snapshot)
            env.emulator.step((), 1)
            env._begin()
            env.step((0, 0, 0, 0))  # one still choice, so that he counts as standing
            paid = [round(env.step(choice)[1], 2) for choice in choices]
            return paid, env.drops

        thin = None
        for snapshot in pickle.load(open(bank_file, "rb")):
            env.emulator.load(snapshot)
            begin = states.read(env.emulator)
            env.emulator.step((), 40)
            still = states.read(env.emulator)
            env.emulator.load(snapshot)
            env.emulator.step(("DOWN",), 40)
            if begin.status == states.PLAYING and still.y == begin.y and states.read(env.emulator).y > begin.y + 20:
                thin = snapshot
                break
        print("on a floor that crouch drops him through, three choices each (what each paid, drops counted):")
        for name, choice in (("nothing", (0, 0, 0, 0)), ("crouch", (0, 2, 0, 0)), ("crouch and jump", (0, 2, 1, 0)),
                             ("jump", (0, 0, 1, 0)), ("aim up", (0, 1, 0, 0))):
            print(f"  {name}: {from_here(thin, [choice] * 3)}")
        env.reset()
        solid = env.emulator.save()
        print("on the solid first platform of stage 1:")
        for name, choices in (("crouch", [(0, 2, 0, 0)] * 3), ("crouch and right, off the platform's end", [(2, 2, 0, 0)] * 20),
                              ("right, off the platform's end", [(2, 0, 0, 0)] * 20)):
            paid, drops = from_here(solid, choices)
            print(f"  {name}: drops counted {drops}, charged for drops {sum(1 for p in paid if p <= -0.4)} times")
    env.close()
    if problems:
        raise SystemExit("the button list is wrong")


if __name__ == "__main__":
    main()
