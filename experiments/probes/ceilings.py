"""How often a solid block is over Pit's head where he can stand: the real stage 1 against the gym's levels.

Run from the repository root:
    venv/bin/python -m experiments.probes.ceilings [EACH]

Diagnostic comparing overhead ceiling density on Stage 1 against procedural gym levels.

Everything is read from the map the player is sent (block_map.stage_blocks), the
same way for the stage and for the gym:

- a standing place is a box that is not solid, with a solid block or a thin
  floor directly under it;
- it is covered if a solid block is 2 to 4 boxes above it, in its own column:
  over his head (he is two boxes tall), low enough to stop a jump.

Printed for the real stage 1 and for EACH levels of each kind (50 unless told
otherwise) of the pools nine-hours (the seven kinds 016 and 020 trained on) and
new-kinds-2 (the walled kinds no-fall and switchback, which 019 trained on): the
share of standing places that are covered, the share of levels with at least one,
whether the place each attempt starts from is covered, and how far he must walk
from there, along his floor, to a standing place that is not covered ("way out";
cave levels in pool caves-1 were added to address this). Then the map round the
start of stage 1 and of the first level of each kind, to check by eye. Nothing is
judged and nothing trains.
"""

import sys

import numpy as np
import yaml

from experiments.train_screen import block_map as bm

COVER_FROM, COVER_TO = 2, 4      # boxes above his feet
KINDS = ("flat", "wide-short", "flat-stretches", "mixed-jumps", "long-jumps", "thin-floors", "everything",
         "no-fall", "switchback", "cave", "low-cave")


def covered(blocks):
    """Two arrays the shape of blocks (bottom row first): where he can stand, and which of those are covered."""
    solid = blocks == bm.SOLID
    holds = solid | (blocks == bm.THIN)
    standing = np.zeros_like(solid)
    standing[1:] = holds[:-1] & ~solid[1:]
    over = np.zeros_like(solid)
    for up in range(COVER_FROM, COVER_TO + 1):
        over[:-up] |= solid[up:]
    return standing, standing & over


def way_out(standing, cover, row, column):
    """Columns he must walk along his row, over standing places, to one that is not covered; None if there is none."""
    for distance in range(bm.COLUMNS):
        for step in (-1, 1):
            c = column + step * distance
            if not 0 <= c < bm.COLUMNS:
                continue
            between = range(column, c + step, step) if distance else [column]
            if all(standing[row, b] for b in between) and not cover[row, c]:
                return distance
    return None


def start_box(reading):
    up, across = bm.feet(reading)
    return up // bm.BLOCK, (across // bm.BLOCK) % bm.COLUMNS


def drawing(blocks, row, column, below=3, above=7):
    """The boxes round (row, column), top first: # solid, = thin, D door, P his feet, . nothing."""
    lines = []
    for r in range(row + above, row - below - 1, -1):
        if not 0 <= r < len(blocks):
            continue
        line = ""
        for c in range(bm.COLUMNS):
            kind = blocks[r, c]
            line += "P" if (r, c) == (row, column) else "#" if kind == bm.SOLID else "=" if kind == bm.THIN else "D" if kind == bm.DOOR else "."
        lines.append(line)
    return "\n".join("    " + line for line in lines)


def stage1():
    from experiments.play_real import stage_env
    saved = yaml.safe_load(open("experiments/train_gym/config.yaml"))
    saved["view"]["style"] = "map"
    env, _ = stage_env(saved)
    env.reset(seed=100)
    blocks, (row, column) = env.blocks, start_box(env.reading)
    env.close()
    return blocks, row, column


def gym(each):
    from experiments.train_gym.env import GymEnv
    saved = yaml.safe_load(open("experiments/train_gym/config.yaml"))
    config = dict(saved, pool="nine-hours+new-kinds-2+caves-1+low-caves-1", kinds={kind: 1 for kind in KINDS},
                  view=dict(saved["view"], style="map"), starts=dict(saved["starts"], true_start_share=1.0))
    env = GymEnv(config)
    for kind in KINDS:
        for line in env.pool[kind][:each]:
            env.reset(seed=0, options={"kind": kind, "seed": line["seed"], "start": 0})
            yield kind, line["seed"], bm.stage_blocks(env.emulator, "solid"), start_box(env.reading)


def main():
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    blocks, row, column = stage1()
    standing, cover = covered(blocks)
    print(f"covered = a solid block {COVER_FROM} to {COVER_TO} boxes above a standing place, in its column")
    print(f"{'':>16} {'levels':>7} {'standing places':>16} {'covered':>8} {'levels with one':>16} {'start covered':>14}"
          f"  way out from the start: middle, most, never")
    print(f"{'real stage 1':>16} {1:>7} {int(standing.sum()):>16} {cover.sum() / standing.sum():>8.0%} "
          f"{'yes' if cover.any() else 'no':>16} {'yes' if cover[row, column] else 'no':>14}  {way_out(standing, cover, row, column)}")
    first = {}
    totals = {}
    for kind, seed, level, (r, c) in gym(each):
        s, v = covered(level)
        t = totals.setdefault(kind, [0, 0, 0, 0, 0, 0, []])
        t[6].append(way_out(s, v, r, c) if 0 <= r < len(level) else None)
        t[0] += 1
        t[1] += int(s.sum())
        t[2] += int(v.sum())
        t[3] += int(v.any())
        t[4] += int(bool(v[r, c])) if 0 <= r < len(level) else 0
        t[5] += int(bool(s[r, c])) if 0 <= r < len(level) else 0
        first.setdefault(kind, (seed, level, r, c))
    for kind, (levels, places, cov, with_one, start_cov, start_ok, outs) in totals.items():
        found = sorted(out for out in outs if out is not None)
        print(f"{kind:>16} {levels:>7} {places:>16} {cov / places:>8.0%} {with_one:>12} of {levels:<3}"
              f"{start_cov:>6} of {levels:<3}  {found[len(found) // 2] if found else '-'}, {found[-1] if found else '-'}, "
              f"{len(outs) - len(found)}   (start found as a standing place in {start_ok})")
    print("\nThe real stage 1, round his start (P is his feet):")
    print(drawing(blocks, row, column))
    for kind, (seed, level, r, c) in first.items():
        print(f"\n{kind}, seed {seed}, round his start:")
        print(drawing(level, r, c))


if __name__ == "__main__":
    main()
