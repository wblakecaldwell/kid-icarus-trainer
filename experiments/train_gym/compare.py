"""Draws two gym training runs on the same graph, to compare them.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.compare RUN RUN [across=attempts|minutes] [upto=shorter|all] [ATTEMPTS_IN_A_GROUP]

Each RUN is a run's number ("16") or its name. It reads both runs'
attempts.csv and writes compare-with-NNN.svg into the second run's folder.
It can be run while training is going on.

- across=attempts (the default, as graph.py draws): along the bottom, the
  number of attempts made so far. across=minutes: minutes of training, so
  that both runs have had the same amount of play at each point; a run whose
  attempts last longer makes fewer of them in a minute.
- upto=shorter (the default): both runs are drawn only as far as the one
  that has got less far, so neither line is squeezed into a corner. upto=all
  draws each run to its end.

Three parts, as in graph.py: how far he gets (share of a level's platforms
reached, true starts only); how often an attempt reaches the door (every
attempt); and reaching the door for each kind of level (true starts only,
in groups five times as big). The first run is drawn in blue, the second in
orange. It also prints the numbers as tables. Pictures only; nothing is
judged, and a training score is not a result.
"""

import sys

from experiments.train_gym.graph import (BLUE, INK, KIND_ORDER, LEFT, MOST_POINTS, MUTED, ORANGE, RIGHT, SIZES,
                                         SURFACE, WIDER, WIDTH, Panel, in_groups, read, spread)

COLOURS = (BLUE, ORANGE)


def with_minutes(rows, groups):
    """Adds to each group the minutes of training when its last attempt ended."""
    for group in groups:
        group["minutes"] = float(rows[group["attempts"] - 1]["minutes"])
    return groups


def chart(runs, size, wider, across):
    """runs: [(name, rows)], each already cut to the range drawn."""
    grouped = [with_minutes(rows, in_groups(rows, size)[1]) for _, rows in runs]
    by_kind = [with_minutes(rows, in_groups(rows, wider)[1]) for _, rows in runs]
    kinds = [kind for kind in KIND_ORDER if all(any(row["kind"] == kind for row in rows) for _, rows in runs)]
    most = max(max(group[across] for group in groups) for groups in grouped)
    most = int(most) if across == "attempts" else max(int(most + 0.999), 1)
    wide = WIDTH - LEFT - RIGHT
    unit = "attempts made so far" if across == "attempts" else "minutes of training"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} 790" width="{WIDTH}" height="790" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="790" fill="{SURFACE}"/>',
           f'<text x="{LEFT}" y="28" fill="{INK}" font-size="16">Experiments {runs[0][0]} and {runs[1][0]} in the gym, against {unit}</text>',
           f'<text x="{LEFT}" y="46" fill="{MUTED}">Each point is a group of {size:,} attempts, in the order they ended. '
           f'A training score is not a result.</text>']
    left = LEFT
    for (name, rows), colour in zip(runs, COLOURS):   # the key: which colour is which run
        out.append(f'<circle cx="{left + 5}" cy="66" r="5" fill="{colour}"/>')
        out.append(f'<text x="{left + 15}" y="70" fill="{INK}">{name} ({len(rows):,} attempts drawn)</text>')
        left += 330

    def lines(panel, series, what, labels=True):
        drawn = []
        ends = [panel.down(next((value for _, value in reversed(points) if value is not None), 0)) for points in series]
        for (name, _), colour, points, nudge in zip(runs, COLOURS, series, spread(ends)):
            drawn += panel.line(points, colour, f"{name}, {what}")
            if labels:
                drawn += panel.label(points, name, colour, nudge)
        return drawn

    first = Panel(LEFT, 118, wide, 150, most)
    out += first.frame("How far he gets: share of a level's platforms reached, from the level's true start")
    out += lines(first, [[(group[across], group["reached"]) for group in groups] for groups in grouped], "platforms reached")

    second = Panel(LEFT, 336, wide, 150, most)
    out += second.frame("Reached the door: share of all attempts")
    out += lines(second, [[(group[across], group["door"]) for group in groups] for groups in grouped], "reached the door")
    out.append(f'<text x="{LEFT + wide / 2}" y="{336 + 150 + 36}" fill="{MUTED}" text-anchor="middle">{unit}</text>')

    out.append(f'<text x="{LEFT}" y="572" fill="{INK}" font-size="14">Reached the door, by kind of level: share of attempts from the true start, '
               f'in groups of {wider:,}</text>')
    gap = 16
    small = (WIDTH - LEFT - 20 - gap * (len(kinds) - 1)) / max(len(kinds), 1)
    for place, kind in enumerate(kinds):
        panel = Panel(LEFT + place * (small + gap), 616, small, 110, most)
        out += panel.frame(kind, ticks=(0, 0.5, 1), numbers=place == 0, attempts_ticks=1)
        out += lines(panel, [[(group[across], group["kinds"].get(kind)) for group in groups] for groups in by_kind],
                     f"{kind}, reached the door", labels=False)
    out.append(f'<text x="{LEFT + (WIDTH - LEFT - 20) / 2}" y="768" fill="{MUTED}" text-anchor="middle">{unit}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n", kinds, grouped, by_kind


def table(runs, kinds, grouped, across, what):
    def cell(value):
        return "    -" if value is None else f"{value:5.0%}"
    names = [name for name, _ in runs]
    print(f"\n{what}")
    print(f"{'attempts':>9} {'minutes':>9}   " + "   ".join(f"{column:>13}" for column in what_columns(kinds, names)))
    for pair in zip(*grouped):
        if kinds:
            cells = [f"{cell(a['kinds'].get(kind))} {cell(b['kinds'].get(kind))}" for kind in kinds for a, b in [pair]]
        else:
            cells = [f"{cell(pair[0][key])} {cell(pair[1][key])}" for key in ("reached", "door")]
        minutes = " / ".join(f"{group['minutes']:.0f}" for group in pair)
        print(f"{pair[0]['attempts']:>9,} {minutes:>9}   " + "   ".join(f"{text:>13}" for text in cells))


def what_columns(kinds, names):
    return [kind[:13] for kind in kinds] if kinds else ["reached", "door"]


def main():
    from experiments.runs import find_run
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    across, upto = options.get("across", "attempts"), options.get("upto", "shorter")
    if across not in ("attempts", "minutes") or upto not in ("shorter", "all") or len(words) not in (2, 3):
        raise SystemExit(__doc__)
    folders = [find_run(word) for word in words[:2]]
    runs = [(folder.name.split("-")[0], read(folder / "attempts.csv")) for folder in folders]
    if upto == "shorter":
        if across == "attempts":
            end = min(len(rows) for _, rows in runs)
            runs = [(name, rows[:end]) for name, rows in runs]
        else:
            end = min(float(rows[-1]["minutes"]) for _, rows in runs if rows)
            runs = [(name, [row for row in rows if float(row["minutes"]) <= end]) for name, rows in runs]
    fewest = min(len(rows) for _, rows in runs)
    size = int(words[2]) if len(words) > 2 else next((size for size in SIZES if fewest // size <= MOST_POINTS), SIZES[-1])
    if fewest < size:
        raise SystemExit(f"{fewest} attempts drawn for one run: not enough for one group of {size}")
    wider = size * WIDER if fewest >= 2 * size * WIDER else size
    picture, kinds, grouped, by_kind = chart(runs, size, wider, across)
    out = folders[1] / f"compare-with-{runs[0][0]}.svg"
    out.write_text(picture)
    names = [name for name, _ in runs]
    table(runs, [], grouped, across, f"Each pair of numbers: {names[0]}, then {names[1]}. 'reached': share of platforms, true starts; "
                                     f"'door': share of all attempts. Minutes: when the group ended, {names[0]} / {names[1]}.")
    table(runs, kinds, by_kind, across, f"Reached the door from the true start, by kind, in groups of {wider:,}: {names[0]}, then {names[1]}.")
    if across == "minutes":
        print("\nThe tables pair the runs' groups by number of attempts, as the picture does not; read the minutes column.")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
