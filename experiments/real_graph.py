"""Draws how high gym players get on the real stage 1, copy by copy, several runs on one graph.

Run from the repository root, after `experiments.play_real RUN copies=all` for each run:
    venv/bin/python -m experiments.real_graph RUN RUN ... [out=PATH]

It reads each run's real-stage1-copies.csv (every saved copy, the same fixed
number of attempts from the start of stage 1) and writes one SVG, by default
docs/images/real-stage1-NNN-NNN.svg. Three parts, top to bottom, each against
the minutes of training at which the copy was saved:

1. the best attempt: how high Pit got, in pixels (stage 1 is about 2,635);
2. the middle attempt (the median), in pixels;
3. how many attempts got above 250 pixels.

One colour per run, in the order named, as graph.py and compare.py use them;
each line is named at its end as well, so colour is never the only clue. Each
point says its numbers when pointed at. It also prints the numbers as a table.
Pictures only; nothing is judged, and nothing here is a result (D-003, D-006).
"""

import csv
import sys
from pathlib import Path

from experiments.runs import find_run
from experiments.train_gym.graph import AQUA, BLUE, GRID, INK, MUTED, ORANGE, SURFACE

COLOURS = (BLUE, ORANGE, AQUA)
WIDTH, LEFT, RIGHT, PANEL, GAP = 940, 70, 120, 170, 70
ABOVE = 250


def read(run):
    """{minutes: [heights]} for a run's copies; the final model is put at the run's length."""
    by_copy = {}
    with open(run / "real-stage1-copies.csv") as file:
        for row in csv.DictReader(file):
            by_copy.setdefault(row["minutes"], []).append(int(row["climbed"]))
    numbered = {int(minutes): heights for minutes, heights in by_copy.items() if minutes != "end"}
    if "end" in by_copy:
        numbered[max(numbered, default=0) + 30] = by_copy["end"]
    return dict(sorted(numbered.items()))


def nice_top(value):
    for step in (5, 10, 25, 50, 100, 250, 500, 1000, 2500):
        if value <= step * 4:
            return step * -(-value // step), step
    return value, value // 4


def chart(runs):
    most_minutes = max(max(copies) for _, copies in runs)
    measures = [("Best attempt: height reached, pixels", lambda heights: max(heights)),
                ("Middle attempt (median): height reached, pixels", lambda heights: sorted(heights)[len(heights) // 2]),
                (f"Attempts above {ABOVE} pixels, of each copy's attempts", lambda heights: sum(h > ABOVE for h in heights))]
    height = 110 + len(measures) * (PANEL + GAP)
    wide = WIDTH - LEFT - RIGHT
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
           f'<text x="{LEFT}" y="28" fill="{INK}" font-size="16">The real stage 1, from its start: every saved copy of each player</text>',
           f'<text x="{LEFT}" y="46" fill="{MUTED}">Each point is one copy, saved at that many minutes of training; the same '
           f'attempts for each copy, no learning. Not a result.</text>']
    left = LEFT
    for (name, _), colour in zip(runs, COLOURS):
        out.append(f'<circle cx="{left + 5}" cy="66" r="5" fill="{colour}"/><text x="{left + 15}" y="70" fill="{INK}">{name}</text>')
        left += 220

    def across(minutes):
        return LEFT + wide * minutes / most_minutes

    for place, (title, measure) in enumerate(measures):
        top = 110 + place * (PANEL + GAP)
        values = {name: {minutes: measure(heights) for minutes, heights in copies.items()} for name, copies in runs}
        biggest, step = nice_top(max(max(v.values()) for v in values.values()) or 1)
        down = lambda value: top + PANEL * (1 - value / biggest)
        out.append(f'<text x="{LEFT}" y="{top - 12}" fill="{INK}" font-size="14">{title}</text>')
        for tick in range(0, int(biggest) + 1, int(step)):
            out.append(f'<line x1="{LEFT}" x2="{LEFT + wide}" y1="{down(tick):.1f}" y2="{down(tick):.1f}" stroke="{GRID}"/>')
            out.append(f'<text x="{LEFT - 8}" y="{down(tick) + 4:.1f}" fill="{MUTED}" text-anchor="end">{tick:,}</text>')
        for minutes in range(0, int(most_minutes) + 1, 60):
            out.append(f'<text x="{across(minutes):.1f}" y="{top + PANEL + 17}" fill="{MUTED}" text-anchor="middle">{minutes}</text>')
        out.append(f'<text x="{LEFT + wide / 2}" y="{top + PANEL + 36}" fill="{MUTED}" text-anchor="middle">minutes of training</text>')
        ends = []
        for (name, _), colour in zip(runs, COLOURS):
            points = values[name]
            line = " ".join(f"{across(m):.1f},{down(v):.1f}" for m, v in points.items())
            out.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
            for minutes, value in points.items():
                out.append(f'<circle cx="{across(minutes):.1f}" cy="{down(value):.1f}" r="4" fill="{colour}" stroke="{SURFACE}" stroke-width="2">'
                           f'<title>{name}, copy at {minutes} minutes: {value:,}</title></circle>')
            last = list(points.items())[-1]
            ends.append([down(last[1]), across(last[0]), name, colour])
        ends.sort()
        for index in range(1, len(ends)):   # keep the end labels apart
            ends[index][0] = max(ends[index][0], ends[index - 1][0] + 15)
        for y, x, name, colour in ends:
            out.append(f'<text x="{x + 10:.1f}" y="{y + 4:.1f}" fill="{INK}">{name}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    folders = [find_run(word) for word in words]
    runs = [(folder.name[:3], read(folder)) for folder in folders]
    print(f"{'run':>4} {'minutes':>8} {'best':>6} {'median':>7} {'above ' + str(ABOVE):>10}")
    for name, copies in runs:
        for minutes, heights in copies.items():
            print(f"{name:>4} {minutes:>8} {max(heights):>6} {sorted(heights)[len(heights) // 2]:>7} {sum(h > ABOVE for h in heights):>10}")
    here = Path(__file__).resolve().parents[1]
    out = Path(options.get("out", here / "docs" / "images" / f"real-stage1-{'-'.join(name for name, _ in runs)}.svg"))
    out.write_text(chart(runs))
    print("saved", out)


if __name__ == "__main__":
    main()
