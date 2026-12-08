"""Saves a visualization of the "two" screen view for inspection.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.preview_views

From the start of stage 1 it walks right, down the step and back, then writes
experiments/train_screen/runs/preview_views.png: the game's own picture, the
near view, the far view, and the far view with the "been here" layer drawn
over it in yellow. All enlarged to be easy to see. No seed; inputs are fixed.
"""

from pathlib import Path

import struct
import zlib

import numpy as np
import yaml

from experiments.train_screen.env import ScreenEnv

HERE = Path(__file__).parent


def save_png(picture, path):
    """Writes rows of red, green, blue bytes as a PNG file, with no extra package."""
    height, width, _ = picture.shape
    rows = b"".join(b"\x00" + row.tobytes() for row in picture)

    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                           + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b""))


def enlarged(picture, by):
    return np.repeat(np.repeat(picture, by, axis=0), by, axis=1)


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["starts"]["bank"] = ""
    env = ScreenEnv(config)
    env.reset()
    for action, steps in ((2, 45), (1, 14), (5, 4)):  # right, part of the way back, then a jump to the right
        for _ in range(steps):
            observation, *_ = env.step(action)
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
    out = HERE / "runs" / "preview_views.png"
    save_png(sheet, out)
    print("saved", out, "| Pit at", env.reading.x, env.reading.y, "| blocks stood on:", int(env.stood.sum()))
    env.close()


if __name__ == "__main__":
    main()
