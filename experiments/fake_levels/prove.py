"""Shows a made-up level can be climbed, by making Pit climb it in the game.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.prove reach
    venv/bin/python -m experiments.fake_levels.prove level SEED SCREENS [FOLDER]

"reach" puts two blocks on an otherwise empty screen, for each distance apart,
and tries a few hundred ways of jumping from one to the other. It prints which
distances Pit can jump. "level" makes the random level for SEED, puts it in the
game, and jumps it block by block; with a FOLDER it saves pictures on the way
and the buttons it pressed. Nothing learns here: it is trial and error from
saved positions, a tool and never a result (D-003, D-006).
"""

import json
import sys
from pathlib import Path

from experiments.fake_levels import generate, level
from experiments.fake_levels.generate import Block
from experiments.probes.common import write_png
from src import state as states
from src.emulator import Emulator

WIDTH = level.COLUMNS * level.BLOCK
STANDS_LEFT, STANDS_RIGHT = 17, 24  # he stands on a block with his position from this far left of its left edge to this far right
JUMPS_LEFT, JUMPS_RIGHT = 1, 12     # but a jump only starts with his position from this far left of the edge to this far right
RUN_UP = 8                          # pixels walked in the direction of the jump before it
SCREEN = 240


def altitude(reading):
    return reading.height + SCREEN - reading.y


class Climber:
    def __init__(self):
        self.emulator = Emulator()
        level.to_layout(self.emulator)
        self.layout = self.emulator.save()
        self.pressed = []  # the buttons held on every frame since the level was put in

    def begin(self, screens, **options):
        self.emulator.load(self.layout)
        level.install(self.emulator, screens, **options)
        self.pressed = []
        self.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES)

    def step(self, buttons, frames=1):
        self.emulator.step(buttons, frames)
        self.pressed += [buttons] * frames

    def save(self):
        return self.emulator.save(), len(self.pressed)

    def load(self, saved):
        snapshot, count = saved
        self.emulator.load(snapshot)
        del self.pressed[count:]

    def read(self):
        return states.read(self.emulator)

    def stands_on(self, block):
        """Is he at rest on this block? Looked at twice, a third of a second apart."""
        first = self.read()
        if first.status != states.PLAYING or abs(altitude(first) - generate.standing_altitude(block)) > 2:
            return False
        left = block.column * level.BLOCK
        if not (first.x - (left - STANDS_LEFT)) % WIDTH <= STANDS_LEFT + STANDS_RIGHT:
            return False
        self.step((), 20)
        second = self.read()
        return second.status == states.PLAYING and (second.x, altitude(second)) == (first.x, altitude(first))

    def walk_to(self, x):
        for _ in range(80):
            now = self.read()
            if now.status != states.PLAYING:
                return False
            if now.x == x:
                return True
            self.step(("RIGHT",) if (x - now.x) % WIDTH < WIDTH // 2 else ("LEFT",))
        return False

    def jump(self, here, there, way):
        """Try ways of jumping from one block to another; leave him on the second and say how, or put him back."""
        begin = self.save()
        side, button = (JUMPS_RIGHT, "RIGHT") if way > 0 else (-JUMPS_LEFT, "LEFT")
        edge = (here.column * level.BLOCK + side) % WIDTH
        landings = [(there.column * level.BLOCK + offset) % WIDTH for offset in range(-STANDS_LEFT, STANDS_RIGHT + 1)]
        for back in (0, 1, 2, 3, 4, 6, 8, 10, 12):
            leave = (edge - way * back) % WIDTH
            self.load(begin)
            # Walk to where he will jump from, arriving in the direction of the jump:
            # turning round as he takes off costs him about six pixels of distance.
            if not (self.walk_to((leave - way * RUN_UP) % WIDTH) and self.walk_to(leave)):
                continue
            ready = self.save()
            travels = sorted({((landing - leave) * way) % WIDTH for landing in landings})
            for hold in (40, 24, 16, 12, 8, 4):
                for travel in travels[::2]:
                    self.load(ready)
                    for frame in range(max(hold, travel)):
                        self.step(((button,) if frame < travel else ()) + (("A",) if frame < hold else ()))
                    self.step((), 50)
                    if self.stands_on(there):
                        return {"from": leave, "jump_held": hold, "sideways_held": travel}
        self.load(begin)
        return None


def reach():
    climber = Climber()
    here = Block(generate.START_ROW, generate.START_COLUMN)
    print("Can he jump from one block to another this far away? Columns are counted from left edge to left edge.")
    for up in (3, 2, 1, 0, -1, -2):
        for way in (1, -1):
            found = []
            for columns in range(1, 9):
                there = Block(here.row + up, (here.column + way * columns) % level.COLUMNS)
                climber.begin(generate.to_screens([here, there], 2)[0], keep_exit=False)
                how = climber.jump(here, there, way)
                found.append(f"{columns}:{'yes' if how else 'no'}")
            print(f"  {up:+d} rows, going {'right' if way > 0 else 'left'}:  " + "  ".join(found))


def climb(seed, screens, folder=None):
    path = generate.make_path(seed, screens)
    print(generate.picture(path, screens))
    climber = Climber()
    ours, below_exit = generate.to_screens(path, screens)
    climber.begin(ours, below_exit=below_exit)
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        write_png(folder / "000-start.png", climber.emulator.screen())
    health_at_start = climber.read().health
    if not climber.stands_on(path[0]):
        print("he does not begin standing on the first block")
        return False
    jumps = list(zip(path, path[1:])) + [(path[-1], generate.way_in(screens))]
    for index, (here, there) in enumerate(jumps, 1):
        steps = {way: ((there.column - here.column) * way) % level.COLUMNS for way in (1, -1)}
        way = min(steps, key=steps.get)
        how = climber.jump(here, there, way)
        if how is None:
            print(f"jump {index} of {len(jumps)} failed: from {here} to {there}")
            if folder:
                write_png(folder / f"{index:03d}-failed.png", climber.emulator.screen())
            return False
        if folder and index % 5 == 0:
            write_png(folder / f"{index:03d}.png", climber.emulator.screen())
    reading = climber.read()
    if reading.health < health_at_start:
        print(f"seed {seed}: climbed, but hurt on the way: health {health_at_start} to {reading.health}. Not a proof (D-028)")
        return False
    print(f"seed {seed}: climbed all {len(jumps)} jumps, the last onto the game's own platform. He stands "
          f"{altitude(reading) - generate.standing_altitude(path[0])} pixels above where he began, health {reading.health}, "
          f"after {len(climber.pressed)} frames")
    if folder:
        write_png(folder / "999-top.png", climber.emulator.screen())
        (folder / "pressed.json").write_text(json.dumps({"seed": seed, "screens": screens, "pressed": climber.pressed}))
    return True


if __name__ == "__main__":
    if sys.argv[1] == "reach":
        reach()
    else:
        ok = climb(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
        sys.exit(0 if ok else 1)
