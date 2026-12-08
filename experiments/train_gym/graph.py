"""Draws how a gym training run went, against the number of attempts made.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.graph RUN [ATTEMPTS_IN_A_GROUP]

RUN is a run's number ("15") or its name, or the path of an attempts.csv file.
It reads the run's attempts.csv, which train.py writes one line to for each
attempt, and writes progress.svg beside it, plotting progress over attempts
grouped in round buckets. The attempts are put in groups in the order they ended; the group size is
chosen so that there are no more than 50 points, unless one is given. It can
be run while training is going on.

Three parts, top to bottom:

1. how far he gets: the share of a level's platforms he reaches, on average;
2. how attempts end: at the door, by a fall, or out of time;
3. how often he reaches the door, for each kind of level.

Parts 1 and 3 count only attempts from a level's true start: a part-way start
begins nearer the door and would flatter him. Part 2 counts every attempt.
Part 3 uses groups five times as big, because it splits each group one
way for each kind; where a group has fewer than 5 attempts of a kind, it leaves a gap.

It also prints the numbers as a table. Pictures only; nothing is judged, and a
training score is not a result.
"""

import csv
import sys
from pathlib import Path

from experiments.train_gym.pay import DOOR, FELL, HIT, HURT, TIME

SIZES = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000)
MOST_POINTS, FEWEST_OF_A_KIND = 50, 5
ROUND_STEPS = [step * ten for ten in (1, 10, 100, 1000, 10000, 100000, 1000000) for step in (1, 2, 5)]
KIND_ORDER = ("flat", "wide-short", "flat-stretches", "mixed-jumps", "long-jumps", "thin-floors", "everything",
              "switchback", "no-fall", "cave", "low-cave", "chute", "up-through")   # shortest and plainest first; the walled kinds (log runs 64 to 69, 82) last
WIDER = 5   # part 3 splits each group one way for each kind, so its groups are this many times as big, or the lines are mostly luck
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # one colour for each thing drawn, in a fixed order
WIDTH, LEFT, RIGHT = 940, 62, 150


def read(path):
    rows = list(csv.DictReader(open(path)))
    for row in rows:
        for column in ("began_at", "reached", "floors"):
            row[column] = int(row[column])
    return rows


def share(rows, test):
    return sum(test(row) for row in rows) / len(rows) if rows else None


def in_groups(rows, size):
    """One entry for each full group of attempts: what parts 1, 2 and 3 draw."""
    kinds = [kind for kind in KIND_ORDER if any(row["kind"] == kind for row in rows)]
    out = []
    for first in range(0, len(rows) - size + 1, size):
        group = rows[first:first + size]
        true = [row for row in group if row["began_at"] == 0]
        by_kind = {}
        for kind in kinds:
            some = [row for row in true if row["kind"] == kind]
            by_kind[kind] = share(some, lambda row: row["ended"] == DOOR) if len(some) >= FEWEST_OF_A_KIND else None
        out.append({"attempts": first + size,
                    "reached": share([row for row in true if row["floors"] > 1], lambda row: row["reached"] / (row["floors"] - 1))
                    if any(row["floors"] > 1 for row in true) else None,   # a nose room has no climb (log run 117)
                    "door": share(group, lambda row: row["ended"] == DOOR),
                    "fell": share(group, lambda row: row["ended"] in (FELL, HURT, HIT)),
                    "time": share(group, lambda row: row["ended"] == TIME),
                    "kinds": by_kind})
    return kinds, out


def count(attempts):
    return f"{attempts // 1000}k" if attempts >= 10000 and attempts % 1000 == 0 else f"{attempts:,}"


class Panel:
    """One set of axes: attempts across, a share from 0 to 100% up."""

    def __init__(self, left, top, width, height, most_attempts):
        self.left, self.top, self.width, self.height, self.most = left, top, width, height, most_attempts

    def across(self, attempts):
        return self.left + self.width * attempts / self.most

    def down(self, value):
        return self.top + self.height * (1 - value)

    def frame(self, title, ticks=(0, 0.25, 0.5, 0.75, 1), numbers=True, attempts_ticks=4):
        out = [f'<text x="{self.left}" y="{self.top - 12}" fill="{INK}" font-size="14">{title}</text>']
        for value in ticks:
            out.append(f'<line x1="{self.left}" x2="{self.left + self.width}" y1="{self.down(value):.1f}" y2="{self.down(value):.1f}" stroke="{GRID}"/>')
            if numbers:
                out.append(f'<text x="{self.left - 8}" y="{self.down(value) + 4:.1f}" fill="{MUTED}" text-anchor="end">{value:.0%}</text>')
        if attempts_ticks > 1:   # round numbers along the bottom, and the last group wherever it falls
            step = next(step for step in ROUND_STEPS if self.most / step <= attempts_ticks + 1)
            marks = list(range(0, self.most + 1, step))
        else:
            marks = [0, self.most]
        for tick, attempts in enumerate(marks):
            anchor = "start" if tick == 0 and attempts_ticks < 3 else "end" if tick == 1 and attempts_ticks < 3 else "middle"
            out.append(f'<text x="{self.across(attempts):.1f}" y="{self.top + self.height + 17}" fill="{MUTED}" text-anchor="{anchor}">{count(attempts)}</text>')
        return out

    def line(self, points, colour, what):
        """A line through the points that have a value, broken where one has none; each point says its value when pointed at."""
        out, run = [], []
        for attempts, value in points + [(None, None)]:
            if value is None:
                if len(run) > 1:
                    out.append(f'<polyline points="{" ".join(run)}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
                elif run:
                    x, y = run[0].split(",")
                    out.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{colour}"/>')
                run = []
            else:
                run.append(f"{self.across(attempts):.1f},{self.down(value):.1f}")
        for attempts, value in points:
            if value is not None:
                out.append(f'<circle cx="{self.across(attempts):.1f}" cy="{self.down(value):.1f}" r="7" fill="{colour}" fill-opacity="0">'
                           f'<title>{what}: {value:.0%} in the group of attempts ending at {attempts:,}</title></circle>')
        return out

    def label(self, points, text, colour, nudge=0):
        """A name at the right-hand end of a line, with a dot of the line's colour; the words stay in ink."""
        last = [(attempts, value) for attempts, value in points if value is not None]
        if not last:
            return []
        x, y = self.across(last[-1][0]), self.down(last[-1][1]) + nudge
        return [f'<circle cx="{x + 10:.1f}" cy="{y:.1f}" r="4" fill="{colour}"/>',
                f'<text x="{x + 19:.1f}" y="{y + 4:.1f}" fill="{INK}">{text}</text>']


def spread(ends, apart=16):
    """Nudges for labels at the ends of lines, so that no two sit on top of each other. `ends` are heights down the picture."""
    order = sorted(range(len(ends)), key=lambda index: ends[index])
    placed, nudges = [], [0] * len(ends)
    for index in order:
        y = ends[index] if not placed else max(ends[index], placed[-1] + apart)
        placed.append(y)
        nudges[index] = y - ends[index]
    return nudges


def chart(rows, size, name):
    kinds, groups = in_groups(rows, size)
    most = groups[-1]["attempts"]
    wide = WIDTH - LEFT - RIGHT
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} 760" width="{WIDTH}" height="760" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="760" fill="{SURFACE}"/>',
           f'<text x="{LEFT}" y="28" fill="{INK}" font-size="16">{name}: progress over {len(rows):,} attempts in the gym</text>',
           f'<text x="{LEFT}" y="46" fill="{MUTED}">Each point is a group of {size:,} attempts, in the order they ended. A training score is not a result.</text>']

    first = Panel(LEFT, 92, wide, 150, most)
    points = [(group["attempts"], group["reached"]) for group in groups]
    out += first.frame("How far he gets: share of a level's platforms reached, from the level's true start")
    out += first.line(points, BLUE, "platforms reached")

    second = Panel(LEFT, 310, wide, 150, most)
    out += second.frame("How attempts end: share of all attempts")
    ends = [("door", "reached the door", BLUE), ("fell", "fell or was hurt", ORANGE), ("time", "ran out of time", AQUA)]
    series = [[(group["attempts"], group[key]) for group in groups] for key, _, _ in ends]
    nudges = spread([second.down(points[-1][1]) for points in series])
    for (key, text, colour), points, nudge in zip(ends, series, nudges):
        out += second.line(points, colour, text)
        out += second.label(points, text, colour, nudge)
    out.append(f'<text x="{LEFT + wide / 2}" y="{310 + 150 + 36}" fill="{MUTED}" text-anchor="middle">attempts made so far</text>')

    # Part 3: one small picture for each kind, all with the same scale, so that no kind needs a colour of its own.
    wider = size * WIDER if len(rows) >= 2 * size * WIDER else size
    _, by_kind = in_groups(rows, wider)
    out.append(f'<text x="{LEFT}" y="546" fill="{INK}" font-size="14">Reached the door, by kind of level: share of attempts from the true start, '
               f'in groups of {wider:,}</text>')
    gap = 16
    small = (WIDTH - LEFT - 20 - gap * (len(kinds) - 1)) / max(len(kinds), 1)
    for place, kind in enumerate(kinds):
        panel = Panel(LEFT + place * (small + gap), 590, small, 110, most)
        points = [(group["attempts"], group["kinds"][kind]) for group in by_kind]
        out += panel.frame(kind, ticks=(0, 0.5, 1), numbers=place == 0, attempts_ticks=1)
        out += panel.line(points, BLUE, f"{kind}, reached the door")
    out.append(f'<text x="{LEFT + (WIDTH - LEFT - 20) / 2}" y="742" fill="{MUTED}" text-anchor="middle">attempts made so far</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n", kinds, groups, by_kind


def table(kinds, groups):
    def cell(value):
        return "    -" if value is None else f"{value:5.0%}"
    print(f"{'attempts':>9}  reached   door   fell   time   " + "  ".join(f"{kind[:9]:>9}" for kind in kinds))
    for group in groups:
        print(f"{group['attempts']:>9,}    {cell(group['reached'])}  {cell(group['door'])}  {cell(group['fell'])}  {cell(group['time'])}   "
              + "  ".join(f"{cell(group['kinds'][kind]):>9}" for kind in kinds))


def main():
    wanted = sys.argv[1]
    if wanted.endswith(".csv"):
        path, name = Path(wanted), Path(wanted).stem
    else:
        from experiments.runs import find_run
        path, name = find_run(wanted) / "attempts.csv", "Experiment " + find_run(wanted).name
    rows = read(path)
    size = int(sys.argv[2]) if len(sys.argv) > 2 else next((size for size in SIZES if len(rows) // size <= MOST_POINTS), SIZES[-1])
    if len(rows) < size:
        raise SystemExit(f"{len(rows)} attempts so far: not enough for one group of {size}")
    picture, kinds, groups, by_kind = chart(rows, size, name)
    out = path.with_name("progress.svg")
    out.write_text(picture)
    table(kinds, groups)
    if by_kind is not groups and by_kind[0]["attempts"] != size:
        print(f"\nby kind, as drawn, in groups of {by_kind[0]['attempts']:,}:")
        table(kinds, by_kind)
    print(f"saved {out}: {len(groups)} groups of {size:,} attempts ({len(rows) - len(groups) * size:,} attempts since the last full group are not drawn)")


if __name__ == "__main__":
    main()
