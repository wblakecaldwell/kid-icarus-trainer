"""Makes the pictures of a training run that go in docs/training-notes.md.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.run_pictures RUN_NAME [EARLIER_RUN_NAME]

Writes two files into experiments/train_screen/runs/RUN_NAME/:

- progress.svg: how far the view climbed per attempt during training, minute
  by minute, with the earlier run drawn beside it if one is named;
- highest.png: what the trained player was shown at the highest point of one
  attempt from the start of stage 1 (seed 100), in the "two" view.

It also prints how that attempt went. Pictures only; nothing is judged.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from experiments.runs import find_run
from experiments.train_screen.preview_views import enlarged, save_png

HERE = Path(__file__).parent
INK, MUTED, GRID, THIS_RUN, EARLIER = "#1f2328", "#59636e", "#d8dee4", "#2f6fde", "#8c959f"


def by_minute(run):
    """Average climb per attempt in each minute of training, weighted by how many attempts ended."""
    climbs, attempts = {}, {}
    for row in csv.DictReader(open(find_run(run) / "progress.csv")):
        if row["mean_climb_pixels"]:
            minute = int(float(row["minutes"]))
            climbs[minute] = climbs.get(minute, 0) + float(row["mean_climb_pixels"]) * int(row["attempts"])
            attempts[minute] = attempts.get(minute, 0) + int(row["attempts"])
    minutes = sorted(climbs)
    return [m + 0.5 for m in minutes], [climbs[m] / attempts[m] for m in minutes]


def chart(run, earlier):
    """Draws the chart as an SVG file by hand, so no charting package is needed."""
    width, height, left, right, top, bottom = 820, 400, 60, 130, 50, 50
    lines = [(run, THIS_RUN, "this run")] + ([(earlier, EARLIER, "the run before")] if earlier else [])
    series = [(by_minute(name), colour, label) for name, colour, label in lines]
    most_minutes = 5 * (int(max(m[-1] for (m, _), _, _ in series)) // 5 + 1)
    step = 100 if max(max(c) for (_, c), _, _ in series) > 300 else 20
    most_climb = step * (int(max(max(c) for (_, c), _, _ in series)) // step + 1)

    def across(minute):
        return left + (width - left - right) * minute / most_minutes

    def down(climb):
        return height - bottom - (height - top - bottom) * climb / most_climb

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="13">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{left}" y="26" fill="{INK}" font-size="15">Pixels the view climbed per attempt, '
           f'averaged over each minute of training</text>']
    for climb in range(0, most_climb + 1, step * (2 if most_climb / step > 8 else 1)):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{down(climb):.1f}" y2="{down(climb):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{down(climb) + 4:.1f}" fill="{MUTED}" text-anchor="end">{climb}</text>')
    for minute in range(0, most_minutes + 1, 5):
        out.append(f'<text x="{across(minute):.1f}" y="{height - bottom + 20}" fill="{MUTED}" text-anchor="middle">{minute}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 10}" fill="{MUTED}" text-anchor="middle">minutes of training</text>')
    for (minutes, climbs), colour, label in series:
        points = " ".join(f"{across(m):.1f},{down(c):.1f}" for m, c in zip(minutes, climbs))
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
        out.append(f'<text x="{across(minutes[-1]) + 8:.1f}" y="{down(climbs[-1]) + 4:.1f}" fill="{INK}">{label}</text>')
    out.append("</svg>")
    (find_run(run) / "progress.svg").write_text("\n".join(out) + "\n")
    for (minutes, climbs), _, label in series:
        print(f"{label}: first minute {climbs[0]:.0f} pixels, last minute {climbs[-1]:.0f}; "
              f"every fifth minute {[round(c) for c in climbs[4::5]]}")


def highest(run):
    from stable_baselines3 import PPO

    from experiments.train_screen.env import ScreenEnv

    config = yaml.safe_load((find_run(run) / "config.yaml").read_text())
    config["starts"] = dict(config["starts"], bank="")
    model = PPO.load(find_run(run) / "model", device="cpu")
    model.set_random_seed(100)
    env = ScreenEnv(config)
    observation, _ = env.reset(seed=100)
    best, kept = -1, None
    while True:
        action, _ = model.predict(observation, deterministic=False)
        observation, _, ended, stopped, info = env.step(action)
        climbed = env.best_altitude - env.first_altitude
        if climbed > best and not (ended or stopped):
            best, kept = climbed, (env.emulator.screen().copy(), {k: v.copy() for k, v in observation.items()})
        if ended or stopped:
            break
    game, seen = kept
    grey, been = seen["far"][-2], seen["far"][-1]
    marked = np.stack([grey] * 3, axis=2).astype(float)
    marked[been > 0] = 0.5 * marked[been > 0] + 0.5 * np.array([255, 220, 0])
    panels = [enlarged(game, 2), enlarged(seen["near"][-3:].transpose(1, 2, 0), 3),
              enlarged(marked.astype(np.uint8), 6)]
    sheet = np.full((max(p.shape[0] for p in panels) + 20, sum(p.shape[1] + 20 for p in panels) + 20, 3), 30, np.uint8)
    left = 20
    for panel in panels:
        sheet[10:10 + panel.shape[0], left:left + panel.shape[1]] = panel
        left += panel.shape[1] + 20
    save_png(sheet, find_run(run) / "highest.png")
    print("the attempt:", info["episode_summary"])
    env.close()


def main():
    run = sys.argv[1]
    chart(run, sys.argv[2] if len(sys.argv) > 2 else None)
    highest(run)


if __name__ == "__main__":
    main()
