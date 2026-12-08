"""A survey of the real stage 1, for the next gym (step 1 of the plan in docs/handoff.md, 2026-10-16).

Run from the repository root:
    venv/bin/python -m experiments.probes.survey_stage1 PART

PART is one of:

- layout: stage 1's twelve screens as the game keeps them, drawn as text, top
  first, with which rows of the screen's left and right edges are walled
  (a block that stops Pit from the side in column 0 or 15) and which are open.
- route: the stage 1 clear replay (tests/data/stage1_clear.replay.json) played
  frame by frame, counting each time Pit crosses the screen's side edge (his x goes
  from the last 16 pixels of one side to the first 16 of the other in one frame), and where.
- enemies: the clear replay again, with what the four enemy tables hold for
  each screen, how many sprites other than Pit's are drawn on each screen,
  and a picture every 2 seconds in OUT (outside the repository: game footage).
- attempts RUN COPY: 50 attempts (seed 100) of a gym player on the real
  stage 1, as play_real.py plays them, and how each ended: killed by enemies
  (health ran out), fell (died with health left), stuck (40 seconds with no
  new height), or cleared; on which screen; and its edge crossings.
- below: in gym levels with no deadly fall (the pool test-2's no-fall kind),
  seeded random buttons from the last floors; for each death with health
  left, whether the floor under him was below the bottom of the screen.
- shortcut: gym levels written in with the game's own enemy bytes kept
  (level.install(..., enemies=True)); each level's proof played; what it met.

An experiment: nothing here is judged or a fact until written up in the wiki.
Every input is fixed or seeded.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.fake_levels import level as levels
from src import state as states
from src.emulator import Emulator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "gym-levels" / "survey-stage1"
CLEAR = ROOT / "tests" / "data" / "stage1_clear.replay.json"
# Blocks that stop Pit from the side (log runs 49 and 64), and the thin floors that do not.
SOLID = {0x59, 0x58, 0x53, 0x5B, 0x5C, 0x5A, 0x54, 0x51, 0x55, 0x56}
THIN = {0x40, 0x48}
SPRITES = 0x200          # the game's copy of the sprite list: 64 sprites, four bytes each (row, tile, colours, column)
SCREEN_ROWS = 240


def byte(memory, address):
    return states._byte(memory, address)


def piece_blocks(memory, piece):
    address = byte(memory, levels.PIECES + 2 * piece) | byte(memory, levels.PIECES + 2 * piece + 1) << 8
    rows = []
    while byte(memory, address) != 0xFF:
        count = byte(memory, address)
        rows.append([byte(memory, address + 1 + index) for index in range(count)])
        address += 1 + count
    return rows


def stage_screens(emulator):
    """Stage 1's screens, bottom first, from the game's own list: for each, {(row, column): block}."""
    memory = emulator.memory()
    screens, entry = [], levels.STAGE_LIST
    while True:
        pointer = byte(memory, entry) | byte(memory, entry + 1) << 8
        if pointer == 0xFFFF:
            return screens
        cells, address = {}, pointer + 1
        while byte(memory, address) != 0xFD:
            where, piece = byte(memory, address), byte(memory, address + 1)
            for down, row in enumerate(piece_blocks(memory, piece)):
                for across, block in enumerate(row):
                    if (where >> 4) + down < levels.ROWS and (where & 15) + across < levels.COLUMNS:
                        cells[(where >> 4) + down, (where & 15) + across] = block
            address += 3
        screens.append(cells)
        entry += 2


def symbol(block):
    if block is None or block == 0:
        return " "
    return "#" if block in SOLID else "-" if block in THIN else "."


def layout():
    emulator = Emulator()
    levels.to_layout(emulator)
    screens = stage_screens(emulator)
    seen = Counter(block for cells in screens for block in cells.values())
    print(f"stage 1 has {len(screens)} screens; # stops him from the side, - thin floor, . anything else drawn")
    print("blocks seen and how many times: " + ", ".join(f"{block:02x}{symbol(block)}{count}" for block, count in sorted(seen.items())))
    totals = Counter()
    for number in reversed(range(len(screens))):
        cells = screens[number]
        print(f"\nscreen {number} (counted from the bottom; L and R: is that row of the edge walled)")
        for row in range(levels.ROWS):
            line = "".join(symbol(cells.get((row, column))) for column in range(levels.COLUMNS))
            left, right = cells.get((row, 0)) in SOLID, cells.get((row, 15)) in SOLID
            walled = left or right
            totals["rows"] += 1
            totals["walled"] += walled
            totals["both"] += left and right
            totals["one"] += left != right
            print(f"  {row:2d} |{line}| {'L' if left else ' '}{'R' if right else ' '}")
        rows_walled = sum(cells.get((row, 0)) in SOLID or cells.get((row, 15)) in SOLID for row in range(levels.ROWS))
        totals[f"screen {number}"] = rows_walled
    print(f"\nedge rows over all screens: {totals['rows']}; walled on at least one side: {totals['walled']} "
          f"({totals['walled'] / totals['rows']:.0%}); on both sides: {totals['both']}; on one side only: {totals['one']}")
    print("walled edge rows per screen, bottom first: " + ", ".join(str(totals[f'screen {n}']) for n in range(len(screens))))
    emulator.close()


def frames_of_replay():
    replay = json.loads(CLEAR.read_text())
    return [tuple(buttons) for buttons, frames in replay["inputs"] for _ in range(frames)]


def crossings(previous, reading):
    """+1 when he goes off the right edge and comes in at the left, -1 the other way, 0 if he did not cross."""
    if previous is None or reading.status != states.PLAYING or previous.status != states.PLAYING:
        return 0
    if previous.x >= 240 and reading.x < 16:
        return 1
    if previous.x < 16 and reading.x >= 240:
        return -1
    return 0   # any other jump in x is not a crossing: in the exit doorway x and height jump about (KI-60)


def screen_of(reading):
    """Which of the stage's screens, counted from the bottom, the middle of the view is on."""
    return (reading.height + SCREEN_ROWS // 2) // SCREEN_ROWS


def route():
    emulator = Emulator()
    previous, found, playing, highest = None, [], 0, 0
    for frame, buttons in enumerate(frames_of_replay()):
        emulator.step(buttons)
        reading = states.read(emulator)
        playing += reading.status == states.PLAYING and reading.stage == 0
        if reading.status == states.PLAYING and reading.stage == 0 and frame < 7900:
            highest = max(highest, reading.height)
        way = crossings(previous, reading)
        if way:
            found.append((frame, "off the right, in at the left" if way > 0 else "off the left, in at the right", reading.height, screen_of(reading)))
        previous = reading
    print(f"the clear replay: {len(frames_of_replay())} frames, {playing} of them in play on stage 1; it crosses the side edge {len(found)} times")
    for frame, way, height, screen in found:
        print(f"  frame {frame}: {way}, view at {height} pixels, screen {screen}")
    print(f"highest view before the doorway (frame 7900) {highest} pixels")
    emulator.close()


def other_sprites(memory, reading):
    """Sprites on the screen that are not Pit's: drawn (row below 0xEF) and more than 24 pixels from where he is."""
    count = 0
    for index in range(64):
        row, column = byte(memory, SPRITES + 4 * index), byte(memory, SPRITES + 4 * index + 3)
        if row >= 0xEF:
            continue
        if abs(column - reading.x) < 24 and abs(row - reading.y) < 32:
            continue
        count += 1
    return count


def enemies():
    from experiments.probes.common import write_png
    OUT.mkdir(parents=True, exist_ok=True)
    emulator = Emulator()
    levels.to_layout(emulator)
    memory = emulator.memory()
    count = len(stage_screens(emulator))
    print("the four enemy tables, one byte per screen of stage 1, bottom first (hexadecimal):")
    for table in levels.ENEMY_TABLES:
        print(f"  {table:04x}: " + " ".join(f"{byte(memory, table + n):02x}" for n in range(count)))
    sprites, frames_on, pictures = Counter(), Counter(), []
    pressed = frames_of_replay()
    for frame in range(emulator.frame, len(pressed)):
        emulator.step(pressed[frame])
        reading = states.read(emulator)
        if reading.status != states.PLAYING or reading.stage != 0:
            continue
        screen = screen_of(reading)
        frames_on[screen] += 1
        sprites[screen] += other_sprites(emulator.memory(), reading)
        if frame % 120 == 0:
            name = f"frame{frame:05d}-screen{screen:02d}.png"
            write_png(OUT / name, emulator.screen())
            pictures.append(name)
    print("\nother sprites drawn (not Pit's), on average per frame, by screen of the view, bottom first:")
    for screen in sorted(frames_on):
        print(f"  screen {screen:2d}: {frames_on[screen]:5d} frames, {sprites[screen] / frames_on[screen]:.1f} sprites a frame")
    print(f"{len(pictures)} pictures in {OUT}")
    emulator.close()


def attempts(run_name, copy):
    import torch
    import yaml
    from stable_baselines3 import PPO
    from experiments.play_real import stage_env
    from experiments.runs import find_run
    torch.set_num_threads(1)
    run = find_run(run_name)
    saved = yaml.safe_load((run / "config.yaml").read_text())
    env, _ = stage_env(saved)
    model = PPO.load(run / copy, device="cpu")
    model.set_random_seed(100)
    endings, heights, rows = Counter(), [], []
    for number in range(1, 51):
        observation, _ = env.reset()
        previous, crossed, summary, screens = None, 0, None, Counter()
        while summary is None:
            action, _ = model.predict(observation, deterministic=False)
            observation, _, done, stopped, info = env.step(action)
            crossed += crossings(previous, env.reading) != 0
            if env.reading.status == states.PLAYING:
                previous = env.reading
                screens[screen_of(env.reading)] += 1
            if done or stopped:
                summary = info["episode_summary"]
        how = ("cleared" if summary["cleared"] else "fell" if summary["fell"] else "killed by enemies" if summary["died"]
               else "stuck")
        endings[how] += 1
        climbed = env.best_altitude - env.first_altitude   # how high Pit got, as play_real.py measures it; not the view
        heights.append(climbed)
        last = screen_of(previous) if previous else 0
        rows.append((number, how, climbed, last, summary["hits"], crossed, screens.most_common(1)[0][0]))
    env.close()
    print(f"{run.name} {copy}, 50 attempts on the real stage 1, seed 100")
    print("attempt, ending, climbed, screen at the end, hits, edge crossings, screen he spent longest on")
    for row in rows:
        print("  " + ", ".join(str(value) for value in row))
    print("endings: " + ", ".join(f"{how} {count}" for how, count in endings.most_common()))
    print(f"median {sorted(heights)[25]}, best {max(heights)}")
    by_screen = Counter((how, last) for _, how, _, last, _, _, _ in rows)
    print("ending by screen: " + ", ".join(f"{how} on {screen}: {count}" for (how, screen), count in sorted(by_screen.items(), key=lambda x: (x[0][1], x[0][0]))))
    print(f"attempts with at least one edge crossing: {sum(row[5] > 0 for row in rows)}; crossings in all: {sum(row[5] for row in rows)}")


def below():
    import yaml
    from experiments.fake_levels.generate import standing_altitude
    from experiments.fake_levels.prove import altitude
    from experiments.train_gym.env import GymEnv
    from experiments.train_gym.pay import FELL
    config = yaml.safe_load((ROOT / "experiments" / "train_gym" / "config.yaml").read_text())
    config["pool"], config["kinds"] = "test-2", {"no-fall": 1}
    env = GymEnv(config)
    random = np.random.default_rng(0)
    tries, falls, under, notes = 0, 0, 0, []
    for line in env.pool["no-fall"][:50]:
        level = env.made.get(("no-fall", line["seed"])) or __import__("experiments.train_gym.env", fromlist=["proven_level"]).proven_level(line)
        for start in range(max(1, len(level.floors) - 6), len(level.floors) - 1):
            for _ in range(4):
                env.reset(options={"kind": "no-fall", "seed": line["seed"], "start": start})
                tries += 1
                ended = cut = False
                last = env.reading
                while not (ended or cut):
                    _, _, ended, cut, _ = env.step(random.integers(env.action_space.nvec))
                    if env.reading.status == states.PLAYING:
                        last = env.reading
                if env.pay.ended != FELL:
                    continue
                falls += 1
                column = (last.x + 8) // 16 % 16
                below_him = [standing_altitude(platform) for platform in level.platforms
                             if platform.column <= column < platform.column + platform.floor.width
                             and standing_altitude(platform) <= altitude(last)]
                landing = max(below_him) if below_him else None
                off = landing is not None and landing < last.height
                under += off
                if len(notes) < 8:
                    notes.append(f"seed {line['seed']} start {start}: last seen at altitude {altitude(last)}, the view's bottom at "
                                 f"{last.height}, the floor under him at {landing}: {'below the screen' if off else 'on the screen'}")
    print(f"no-fall levels (test-2, first 50), seeded random buttons from the last floors: {tries} attempts, {falls} ended as a "
          f"fall (died with health left); in {under} of those the floor under him was below the bottom of the screen")
    for note in notes:
        print("  " + note)
    env.close()


def shortcut():
    import yaml
    from experiments.fake_levels import gym_maker
    from experiments.probes.common import write_png
    from experiments.train_gym.env import LEAD_IN, frames_of, proven_level
    from experiments.train_gym.pool import POOLS
    OUT.mkdir(parents=True, exist_ok=True)
    emulator = Emulator()
    levels.to_layout(emulator)
    layout = emulator.save()
    for kind in ("no-fall", "switchback"):
        lines = [json.loads(text) for text in (POOLS / "test-2" / f"{kind}.jsonl").read_text().splitlines()[:10]]
        for line in lines:
            level = proven_level(line)
            emulator.load(layout)
            levels.install(emulator, gym_maker.to_screens(level), enemies=True, keep_exit=False)
            emulator.step((), LEAD_IN)
            start = states.read(emulator)
            lowest, sprites, frames, ended, pictures = start.health, 0, 0, "end of proof", 0
            for frame, buttons in enumerate(frames_of(line)[LEAD_IN:], LEAD_IN):
                emulator.step(buttons)
                reading = states.read(emulator)
                if reading.status != states.PLAYING:
                    ended = "died" if reading.status == states.DYING else f"left play ({reading.status})"
                    break
                if reading.stage != 0:
                    ended = "door"
                    break
                lowest = min(lowest, reading.health)
                sprites += other_sprites(emulator.memory(), reading)
                frames += 1
                if line is lines[0] and frame % 180 == 0:
                    write_png(OUT / f"shortcut-{kind}-{line['seed']}-frame{frame:05d}.png", emulator.screen())
                    pictures += 1
            print(f"{kind} seed {line['seed']}: {len(gym_maker.to_screens(level))} screens; proof ended: {ended}; health {start.health} "
                  f"to {lowest} at lowest; other sprites {sprites / max(frames, 1):.1f} a frame")
    emulator.close()


def main():
    part = sys.argv[1]
    if part == "attempts":
        attempts(sys.argv[2], sys.argv[3])
    else:
        {"layout": layout, "route": route, "enemies": enemies, "below": below, "shortcut": shortcut}[part]()


if __name__ == "__main__":
    main()
