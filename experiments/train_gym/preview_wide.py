"""Saves side-by-side pictures of the "two" and "wide" near views at jump apexes.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.preview_wide [pool=nine-hours] [levels=30]

It plays the proofs of the first LEVELS proven levels of the kinds long-jumps
and everything in the pool, and finds two moments: the top of the jump whose
landing spot is furthest to the side of Pit, and the top of the jump whose
landing spot is furthest below him. For each it writes a picture into
../gym-levels/, beside the repository:

1. the game, centred on Pit as both views cut it, with the "two" near view
   outlined in red and the "wide" near view in yellow, and the landing spot
   (where Pit next stands) marked in green;
2. the "two" near view, dot for dot as the player is sent it, enlarged;
3. the "wide" near view, the same.

It also writes, for each moment, everything the player is sent in each
view, as the videos show it: the sharp picture on the left, and the grey
picture with the "been here" layer in yellow on the right
(wide-view-NAME-model-two.png, -model-wide.png and -model-wide-full.png).

The proofs' buttons are fixed, so it gives the same pictures every time.
Nothing learns here.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

from experiments.train_gym.env import LEAD_IN, GymEnv, frames_of
from experiments.train_gym.pay import Pay
from experiments.train_screen.env import (ABOVE, FULL_WIDTH, NEAR_ABOVE, NEAR_BELOW, NEAR_SIDE, WIDE_ABOVE, WIDE_BELOW,
                                          WIDE_SIDE, ScreenEnv, centred, two_views, wide_full_views, wide_views)
from experiments.record_video import model_view
from experiments.train_screen.preview_views import enlarged, save_png
from src import state as states

HERE = Path(__file__).parent
OUT = HERE.resolve().parents[2] / "gym-levels"
RED, YELLOW, GREEN, BACKGROUND = (230, 40, 40), (255, 220, 0), (40, 220, 80), 30


def jumps(env, line):
    """Each jump in a level's proof: (the game's picture at its top, Pit's reading there, his reading where he next stands,
    the "been here" layer at its top)."""
    env.reset(options={"kind": line["kind"], "seed": line["seed"], "start": 0})
    pressed, every = frames_of(line), env.config["frames_per_step"]
    pay = Pay(env.level, env.config["reward"], states.read(env.emulator))
    highest = None   # (altitude, picture, reading, been here) of the highest point since he last stood on a new floor
    found = []
    for frame in range(LEAD_IN, len(pressed), every):
        for buttons in pressed[frame:frame + every]:
            env.emulator.step(buttons)
        env.judge()   # as in training: the "been here" layer is brought up to date
        reading = env.reading
        up = ScreenEnv.altitude(reading)
        if highest is None or up > highest[0]:
            highest = (up, env.emulator.screen().copy(), reading, env._been_here().copy())
        before = pay.reached
        pay.after(reading)
        if pay.ended is not None:
            break
        if pay.reached > before:
            found.append((highest[1], highest[2], reading, highest[3]))
            highest = None
    return found


def to_side(top, landing):
    across = abs((landing.x - top.x) % FULL_WIDTH)
    return min(across, FULL_WIDTH - across)


def below(top, landing):
    return ScreenEnv.altitude(top) - ScreenEnv.altitude(landing)


def outline(picture, top, left, bottom, right, colour, thick=2):
    top, left, bottom, right = max(top, 0), max(left, 0), min(bottom, picture.shape[0]), min(right, picture.shape[1])
    picture[top:top + thick, left:right] = colour
    picture[bottom - thick:bottom, left:right] = colour
    picture[top:bottom, left:left + thick] = colour
    picture[top:bottom, right - thick:right] = colour


def sheet_for(frame, top, landing):
    whole = centred(frame, top.x, top.y, 1).copy()
    middle = FULL_WIDTH // 2
    # Where he next stands, in the centred picture: his feet, so many pixels across and below the middle of Pit.
    across = ((landing.x - top.x + FULL_WIDTH // 2) % FULL_WIDTH) - FULL_WIDTH // 2
    down = below(top, landing)
    row, column = ABOVE + 12 + down, middle + across
    outline(whole, row - 4, column - 8, row + 4, column + 8, GREEN)
    outline(whole, ABOVE - NEAR_ABOVE, middle - NEAR_SIDE, ABOVE + NEAR_BELOW, middle + NEAR_SIDE, RED)
    outline(whole, ABOVE - WIDE_ABOVE, middle - WIDE_SIDE, ABOVE + WIDE_BELOW, middle + WIDE_SIDE, YELLOW)
    old = enlarged(two_views(frame, top.x, top.y)[0].transpose(1, 2, 0), 3)
    new = enlarged(wide_views(frame, top.x, top.y)[0].transpose(1, 2, 0), 3)
    panels = [enlarged(whole, 2), old, new]
    sheet = np.full((max(p.shape[0] for p in panels) + 20, sum(p.shape[1] + 20 for p in panels) + 20, 3), BACKGROUND, np.uint8)
    left = 20
    for panel in panels:
        sheet[10:10 + panel.shape[0], left:left + panel.shape[1]] = panel
        left += panel.shape[1] + 20
    return sheet


def main():
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["pool"] = options.get("pool", "nine-hours")
    config["view"]["style"] = "wide"
    config["kinds"] = {kind: (1 if kind in ("long-jumps", "everything") else 0) for kind in config["kinds"]}
    env = GymEnv(config)
    every_jump = []
    for kind in ("long-jumps", "everything"):
        for line in env.pool[kind][:int(options.get("levels", 30))]:
            every_jump += [(line, *jump) for jump in jumps(env, line)]
    OUT.mkdir(exist_ok=True)
    for name, measure in (("furthest-to-the-side", to_side), ("furthest-below", below)):
        line, frame, top, landing, been = max(every_jump, key=lambda jump: measure(jump[2], jump[3]))
        out = OUT / f"wide-view-{name}.png"
        save_png(sheet_for(frame, top, landing), out)
        for style, views in (("two", two_views), ("wide", wide_views), ("wide-full", wide_full_views)):
            near, far = views(frame, top.x, top.y)
            save_png(model_view({"near": near, "far": np.concatenate([far, been[None]])}, 1),
                     OUT / f"wide-view-{name}-model-{style}.png")
        print(f"saved {out}: {line['kind']} seed {line['seed']}, at the top of the jump the landing spot is "
              f"{to_side(top, landing)} pixels to the side and {below(top, landing)} pixels below Pit "
              f"(the two view shows {NEAR_SIDE} to the side and {NEAR_BELOW} below; the wide view {WIDE_SIDE} and {WIDE_BELOW})")
    env.close()


if __name__ == "__main__":
    main()
