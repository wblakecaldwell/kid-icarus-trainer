"""Shows a level from gym_maker.py can be climbed unhurt, by making Pit climb it in the game.

Run from the repository root:
    venv/bin/python -m experiments.fake_levels.gym_prove level KIND SEED
    venv/bin/python -m experiments.fake_levels.gym_prove count HOW_MANY [KIND ...]
    venv/bin/python -m experiments.fake_levels.gym_prove pool KIND FIRST_SEED HOW_MANY

"level" makes one level, climbs it step by step, and plays the buttons back.
"count" does that for seeds 0 to HOW_MANY - 1 of each kind and prints how many
were proven, which steps failed, and how many of each floor, jump size, walk
and drop the proven levels hold between them. "pool" does the same for one kind
from FIRST_SEED on, and adds each proof to `experiments/fake_levels/pool/KIND.jsonl`:
one line for each proven level, with its seed, a fingerprint of its layout, and
the buttons. A level whose fingerprint no longer matches what the maker makes
for that seed has no proof.

A proof (D-027, D-028) is a list of button presses that, played back twice from
the moment the layout arrives, ends both times with the stage finished through
the level's exit door, health never lower than it began, and the game in the
same state.
Nothing learns here: it is trial and error from saved positions, a tool and
never a result (D-003, D-006).
"""

import hashlib
import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

from experiments.fake_levels import gym_maker, level as levels
from experiments.fake_levels.gym_maker import DOOR, DROP, JUMP, WALK
from experiments.fake_levels.prove import JUMPS_LEFT, JUMPS_RIGHT, RUN_UP, WIDTH, Climber, altitude
from src import state as states

POOL = Path(__file__).resolve().parent / "pool"
CROUCH_FRAMES = 30   # how long crouch is held to drop through a thin floor (log run 49)
DOOR_FRAMES = 600    # how long to wait for the stage to end once he walks at the door; it took about 330 (log run 51)
SETTLE_FRAMES = 50   # he slides on for a few pixels after a walk; wait this long before judging where he stands


def _towards(climber, x, around):
    """Walk to x along a platform. The stage wraps round, so the direction is judged from the platform's middle."""
    def offset(position):
        return (position - around + WIDTH // 2) % WIDTH - WIDTH // 2
    for _ in range(300):
        now = climber.read()
        if now.status != states.PLAYING:
            return False
        if now.x == x % WIDTH:
            return True
        climber.step(("RIGHT",) if offset(x) > offset(now.x) else ("LEFT",))
    return False


def hop(climber, step):
    """Jump onto a block right beside him and higher up: rise first, and only then move across, or its side stops him."""
    begin = climber.save()
    button = "RIGHT" if step.way > 0 else "LEFT"
    edge = step.here.column * levels.BLOCK + (JUMPS_RIGHT if step.way > 0 else -JUMPS_LEFT)
    for back in (0, 4, 8, 12):
        climber.load(begin)
        if not climber.walk_to((edge - step.way * back) % WIDTH):
            continue
        ready = climber.save()
        for hold in (40, 24, 16):
            for wait in (4, 8, 12, 16, 20, 24, 30):
                for travel in (8, 12, 16, 20, 24, 28):
                    climber.load(ready)
                    for frame in range(max(hold, wait + travel)):
                        climber.step(((button,) if wait <= frame < wait + travel else ()) + (("A",) if frame < hold else ()))
                    climber.step((), 50)
                    if climber.stands_on(step.there):
                        return True
    # Only when all of that fails (log run 91, chutes): the spot above is off the block he stands on when that block
    # is one wide, so try every spot along it instead. Tried last, so no level proven before changes its proof.
    left = step.here.column * levels.BLOCK
    for x in range(left - 4, left + levels.BLOCK + 4, 2):
        climber.load(begin)
        if not climber.walk_to(x % WIDTH):
            continue
        ready = climber.save()
        for hold in (40, 24, 16):
            for wait in (0, 4, 8, 12, 16, 20, 24, 30):
                for travel in (4, 8, 12, 16, 20, 24, 28):
                    climber.load(ready)
                    for frame in range(max(hold, wait + travel)):
                        climber.step(((button,) if wait <= frame < wait + travel else ()) + (("A",) if frame < hold else ()))
                    climber.step((), 50)
                    if climber.stands_on(step.there):
                        return True
    climber.load(begin)
    return False


def straight_up(climber, step):
    """Jump straight up through a thin floor overhead onto it (up-through levels, log run 94): stand under the block,
    hold jump. Tried first for a jump with no columns across; the general search is still there if this fails."""
    begin = climber.save()
    middle = step.here.column * levels.BLOCK + levels.BLOCK // 2
    for x in (middle, middle - 4, middle + 4):
        climber.load(begin)
        if not _towards(climber, x, middle):
            continue
        ready = climber.save()
        for hold in (40, 30, 20):
            climber.load(ready)
            climber.step(("A",), hold)
            climber.step((), 50)
            if climber.stands_on(step.there):
                return True
    climber.load(begin)
    return False


def rests_on(climber, platform):
    """Is he at rest anywhere on this platform? After a fall he slides further than after a walk, so any block of it will do."""
    return any(climber.stands_on(gym_maker.Block(platform.row, platform.column + along)) for along in range(platform.floor.width))


def take(climber, step, platform, onto):
    """Make one step of the way, from one platform onto the next; leave him there and say True, or say False."""
    middle = (platform.column * 2 + platform.floor.width) * levels.BLOCK // 2
    if step.kind == JUMP and step.columns == 0 and step.up > 0 and straight_up(climber, step):
        return True
    if step.kind == JUMP:
        side = JUMPS_RIGHT if step.way > 0 else -JUMPS_LEFT
        ready = step.here.column * levels.BLOCK + side - step.way * RUN_UP
        if not _towards(climber, ready, middle):
            # On a ledge one block wide against a wall (a chute, log run 91) that spot is in the wall; the hop below
            # tries every spot along the block. Before this a level stopped here, so no earlier proof changes.
            return step.columns == 1 and step.up > 0 and hop(climber, step)
        if step.columns == 1 and step.up > 0 and hop(climber, step):
            return True
        return climber.jump(step.here, step.there, step.way) is not None
    if step.kind == DOOR:
        stage = climber.read().stage
        for frame in range(DOOR_FRAMES):
            climber.step(("RIGHT" if step.way > 0 else "LEFT",) if frame < 120 else ())
            if climber.read().stage == stage + 1:
                return True
        return False
    if step.kind == WALK:
        # A step down beside him: the block he is leaving holds him until he is well past its edge, so walk further.
        along = 4 if step.up == 0 or step.columns > 1 else 10 if step.way > 0 else -2
        if not _towards(climber, step.there.column * levels.BLOCK + along, middle):
            return False
        climber.step((), SETTLE_FRAMES)
        return rests_on(climber, onto)
    if not _towards(climber, step.here.column * levels.BLOCK + 4, middle):
        return False
    climber.step((), SETTLE_FRAMES)
    climber.step(("DOWN",), CROUCH_FRAMES)
    climber.step((), 50)
    return rests_on(climber, onto)


def climb(climber, level):
    """Go through a level to its door. Gives (the buttons pressed, None), or (None, the step that could not be made)."""
    climber.begin(gym_maker.to_screens(level), keep_exit=False)
    health = climber.read().health
    start = gym_maker.Step(WALK, 1, level.platforms[0].end(-1), gym_maker.Block(gym_maker.START_ROW, gym_maker.START_COLUMN))
    if not climber.stands_on(start.there):
        return None, start
    for step, platform, onto in zip(level.steps, level.platforms, level.platforms[1:]):
        if climber.read().health < health or not take(climber, step, platform, onto):
            return None, step
    return list(climber.pressed), None


def plays_back(climber, level, pressed):
    """Play the buttons back twice. True if both finish the stage, never below the health he began with, in the same state."""
    ends = []
    for _ in range(2):
        climber.emulator.load(climber.layout)
        levels.install(climber.emulator, gym_maker.to_screens(level), keep_exit=False)
        for frame, buttons in enumerate(pressed):
            now = climber.read()
            if frame == levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES:
                health, stage = now.health, now.stage   # read when the player first has control, as the climb did
            elif frame > levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES and now.stage == stage and now.health < health:
                return False
            climber.emulator.step(buttons)
        if climber.read().stage != stage + 1:
            return False
        ends.append(climber.emulator.fingerprint())
    return ends[0] == ends[1]


def prove(climber, level):
    """(the proof, None) or (None, why not)."""
    pressed, failed = climb(climber, level)
    if pressed is None:
        return None, failed
    if not plays_back(climber, level, pressed):
        return None, "the buttons did not play back the same"
    return pressed, None


def describe(step):
    return f"{step.kind} {step.size} {step.up:+d} rows, {step.columns} columns going {'right' if step.way > 0 else 'left'}".replace("  ", " ")


def fingerprint(level):
    """A short name for a level's layout, to tell whether a proof still belongs to what the maker makes."""
    # Walls and scenery count only where a level has them, so the fingerprints of the earlier kinds are unchanged.
    layout = (level.platforms, level.steps, level.scenery) if level.scenery else (level.platforms, level.steps)
    return hashlib.sha256(repr(layout).encode()).hexdigest()[:16]


def count(seeds, kinds, save=False):
    climber = Climber()
    for kind in kinds:
        proven, failures, no_level = [], Counter(), 0
        for seed in seeds:
            try:
                level = gym_maker.make_level(kind, seed)
            except ValueError:
                no_level += 1
                continue
            pressed, failed = prove(climber, level)
            print(".", end="", flush=True)
            if pressed is None:
                failures[failed if isinstance(failed, str) else describe(failed)] += 1
            else:
                proven.append((level, len(pressed)))
                if save:
                    POOL.mkdir(exist_ok=True)
                    runs = [[list(buttons), len(list(frames))] for buttons, frames in groupby(pressed)]
                    with open(POOL / f"{kind}.jsonl", "a") as pool:
                        pool.write(json.dumps({"kind": kind, "seed": seed, "layout": fingerprint(level), "frames": len(pressed), "pressed": runs}) + "\n")
        print(f"\n{kind}: {len(proven)} of {len(seeds)} seeds proven; {no_level} gave no level; {sum(failures.values())} could not be climbed")
        for what, times in failures.most_common():
            print(f"    failed at: {what}  x{times}")
        if not proven:
            continue
        steps = [step for level, _ in proven for step in level.steps[:-1]]
        floors = Counter(platform.floor.block for level, _ in proven for platform in level.floors)
        heights = sorted(max(platform.row for platform in level.floors) - gym_maker.START_ROW for level, _ in proven)
        jumps = Counter(step.size for step in steps if step.kind == JUMP)
        level_steps = sum(step.up == 0 for step in steps)
        gaps = sum(step.kind == WALK and step.columns == 2 and step.up == 0 for step in steps)
        downs = sum(step.kind == WALK and step.up < 0 for step in steps)
        frames = sorted(length for _, length in proven)
        print(f"    platforms of each kind of block: " + "  ".join(f"{block:02x}:{floors[block]}" for block in gym_maker.BLOCK_KINDS))
        print(f"    jumps: {jumps['short']} short, {jumps['medium']} medium, {jumps['long']} long;  walks: {sum(step.kind == WALK for step in steps)} ({gaps} across a one-block hole, {downs} a step down);"
              f"  drops: {sum(step.kind == DROP for step in steps)};  steps that stay level: {level_steps} of {len(steps)}")
        print(f"    rows climbed: fewest {heights[0]}, middle {heights[len(heights) // 2]}, most {heights[-1]}")
        print(f"    the proof's length in frames: shortest {frames[0]}, middle {frames[len(frames) // 2]}, longest {frames[-1]}")


def one(kind, seed):
    level = gym_maker.make_level(kind, seed)
    print(gym_maker.picture(level))
    climber = Climber()
    pressed, failed = prove(climber, level)
    if pressed is None:
        print(f"{kind} seed {seed}: not proven: {failed if isinstance(failed, str) else describe(failed)}")
        return False
    print(f"{kind} seed {seed}: proven. {len(level.steps)} steps, the last through the door, {len(pressed)} frames, unhurt, and the buttons play back the same twice")
    return True


if __name__ == "__main__":
    if sys.argv[1] == "level":
        sys.exit(0 if one(sys.argv[2], int(sys.argv[3])) else 1)
    if sys.argv[1] == "pool":
        count(range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4])), [sys.argv[2]], save=True)
    else:
        count(range(int(sys.argv[2])), sys.argv[3:] or list(gym_maker.RECIPES))
