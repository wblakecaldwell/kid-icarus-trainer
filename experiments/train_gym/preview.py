"""Saves a visualization of the gym observation for visual inspection.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.preview [KIND SEED]

It puts one proven level in the game (the first proven level of the kind
"everything", unless told otherwise), plays the first four seconds of its proof so that Pit has moved,
and writes ../gym-levels/gym-player-view-KIND-seed-NNN.png, beside the
repository: the game's own picture, the near view, the far view, and the far
view with the "been here" layer drawn over it in yellow. All enlarged. No
seed of its own; inputs are fixed.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

from experiments.train_gym.env import LEAD_IN, GymEnv, frames_of
from experiments.train_screen.preview_views import enlarged, save_png

HERE = Path(__file__).parent
OUT = HERE.resolve().parents[2] / "gym-levels"


def main():
    env = GymEnv(yaml.safe_load((HERE / "config.yaml").read_text()))
    kind = sys.argv[1] if len(sys.argv) > 2 else "everything"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else env.pool[kind][0]["seed"]
    env.reset(options={"kind": kind, "seed": seed, "start": 0})
    pressed, every = frames_of(env.line), env.config["frames_per_step"]
    for frame in range(LEAD_IN, LEAD_IN + 240, every):
        for buttons in pressed[frame:frame + every]:
            env.emulator.step(buttons)
        observation = env.judge()[0]
    game = enlarged(env.emulator.screen(), 2)
    near = enlarged(observation["near"][-3:].transpose(1, 2, 0), 3)
    grey, been = observation["far"][-2], observation["far"][-1]
    far = enlarged(np.stack([grey] * 3, axis=2), 6)
    marked = np.stack([grey] * 3, axis=2).astype(float)
    marked[been > 0] = 0.5 * marked[been > 0] + 0.5 * np.array([255, 220, 0])
    marked = enlarged(marked.astype(np.uint8), 6)
    panels = [game, near, far, marked]
    sheet = np.full((max(p.shape[0] for p in panels) + 20, sum(p.shape[1] + 20 for p in panels) + 20, 3), 30, np.uint8)
    left = 20
    for panel in panels:
        sheet[10:10 + panel.shape[0], left:left + panel.shape[1]] = panel
        left += panel.shape[1] + 20
    OUT.mkdir(exist_ok=True)
    out = OUT / f"gym-player-view-{kind}-seed-{seed:03d}.png"
    save_png(sheet, out)
    print("saved", out, "| he has reached floor", env.pay.reached, "of", len(env.level.floors) - 1)
    env.close()


if __name__ == "__main__":
    main()
