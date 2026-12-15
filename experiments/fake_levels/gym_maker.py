"""Makes short gym levels out of every kind of floor, with flat stretches and jumps of every size.

Run from the repository root, to see a level as text:
    venv/bin/python -m experiments.fake_levels.gym_maker KIND SEED

Generates procedural gym levels covering all standable floor types (including
thin drop-through floors), flat horizontal spans, and mixed short/medium/long
jumps. `generate.py` is the earlier maker of single pink blocks and long jumps
only, kept for backwards compatibility.

A level is a path of platforms. A platform is one of the game's own pieces that
holds Pit (experiments/log.md run 49). The way from one platform to the next is
one of three things:

- a jump, to a platform up to three rows higher or one lower, a short, medium
  or long way off;
- a walk, onto a platform that touches this one or is one block away, at the
  same height or one row down: he walks across a one-block hole without
  falling, and steps down off an edge without jumping;
- a drop, by crouching on a thin floor, onto a platform under it.

A level ends at an exit door of its own, standing on its last platform: the
game's own exit door, which ends the stage when Pit walks into its side. So a
level can end anywhere, and need not climb at all.

Each KIND of level is a recipe: how often each of those is chosen. A level is
made for a kind and a seed, and the same two always give the same level. A
level made here is only a guess that it can be finished; `gym_prove.py` is
what shows it.
"""

from dataclasses import dataclass

import numpy as np

from experiments.fake_levels.generate import REACH, RISES, START_COLUMN, START_ROW, Block
from experiments.fake_levels.level import COLUMNS, ROWS, Piece

HEAD_ROOM_ROWS = 5   # nothing may be this many rows or fewer above where a jump starts, along its path
DROP_ROWS = (3, 4)   # how far under a thin floor the platform he drops onto is
BODY_ROWS = 2        # Pit is this many rows tall: nothing else may be in them over a platform, or beside its ends
CEILING_ROWS = 4     # a platform is at least this far under the top of our screens: room for the door and for a jump
SHORT, MEDIUM, LONG = "short", "medium", "long"
JUMP, WALK, DROP, DOOR = "jump", "walk", "drop", "door"


@dataclass(frozen=True)
class Floor:
    """One of the game's pieces that holds Pit. Its top row is what he stands on."""
    piece: int     # its number in the game's table of pieces
    width: int
    height: int
    block: int     # the kind of block it is made of
    colours: int   # the colours the game's own screens most often give it
    thin: bool     # a crouch drops him through it


# The floors the first world's own screens use, from log run 49. Three more kinds of block held Pit there
# (5b, 5c and 54) but no screen of the first world uses their pieces, so they are left out. So are pieces
# 24 and 25 (blocks 50 and 51): they hold him, but 24 is the stage's exit door, and walking into its side
# ends the stage (log run 50); 25 looks like a door too.
FLOORS = (
    Floor(0x00, 1, 1, 0x40, 1, True), Floor(0x01, 2, 1, 0x40, 1, True), Floor(0x02, 4, 1, 0x40, 1, True),
    Floor(0x1C, 1, 1, 0x48, 2, True), Floor(0x1B, 4, 1, 0x48, 2, True),
    Floor(0x06, 1, 1, 0x59, 3, False), Floor(0x03, 4, 1, 0x59, 3, False), Floor(0x0B, 8, 1, 0x59, 3, False),
    Floor(0x04, 1, 4, 0x58, 1, False), Floor(0x05, 2, 2, 0x58, 1, False), Floor(0x1A, 2, 4, 0x58, 1, False),
    Floor(0x19, 4, 4, 0x58, 1, False),
    Floor(0x18, 1, 1, 0x53, 0, False), Floor(0x23, 4, 1, 0x53, 0, False), Floor(0x08, 1, 4, 0x53, 0, False),
    Floor(0x09, 4, 2, 0x53, 0, False),
    Floor(0x17, 4, 1, 0x5A, 2, False), Floor(0x16, 2, 4, 0x5A, 2, False), Floor(0x1D, 4, 4, 0x5A, 1, False),
    Floor(0x27, 4, 1, 0x55, 1, False),
    Floor(0x28, 3, 1, 0x56, 1, False),
)
EXIT_DOOR = Floor(0x24, 1, 2, 0x50, 0, False)   # not a floor: the stage's exit door, which stands on the last platform
BLOCK_KINDS = sorted({floor.block for floor in FLOORS})


@dataclass(frozen=True)
class Recipe:
    """One kind of level: how often each thing is chosen while it is made."""
    screens: int      # how many screens tall the level may be
    steps: tuple      # the fewest and the most steps before the last platform; it ends sooner if it reaches the top
    rise: tuple       # how often a jump goes 3 rows up, 2 up, 1 up, level, and 1 down
    size: tuple       # how often a jump is short, medium, long
    thin: float       # how many platforms in ten are thin floors
    wide: float       # how many platforms in ten are more than one block wide
    walk: float       # how often the way on is a walk onto a touching platform
    stay_level: float  # after a level step, how often the next is level too: this is what makes flat stretches
    drop: float       # on a thin floor, how often the way on is down through it
    turn: float = 0.2  # how often the path changes from going right to left or back


# Drop frequency increased from 0.5/0.3 to provide more thin-floor drop transitions.
RECIPES = {
    "flat": Recipe(1, (2, 4), (0, 0, 0, 1, 0), (0.3, 0.4, 0.3), thin=0.2, wide=0.6, walk=0.3, stay_level=1.0, drop=0.0),
    "wide-short": Recipe(1, (4, 8), (0.1, 0.35, 0.4, 0.1, 0.05), (0.7, 0.3, 0.0), thin=0.0, wide=0.9, walk=0.05, stay_level=0.2, drop=0.0),
    "flat-stretches": Recipe(2, (10, 18), (0.1, 0.25, 0.25, 0.35, 0.05), (0.3, 0.4, 0.3), thin=0.15, wide=0.6, walk=0.2, stay_level=0.75, drop=0.0),
    "mixed-jumps": Recipe(2, (8, 16), (0.15, 0.35, 0.3, 0.12, 0.08), (0.34, 0.33, 0.33), thin=0.15, wide=0.5, walk=0.05, stay_level=0.3, drop=0.0),
    "long-jumps": Recipe(2, (8, 16), (0.15, 0.4, 0.3, 0.1, 0.05), (0.0, 0.2, 0.8), thin=0.1, wide=0.25, walk=0.0, stay_level=0.2, drop=0.0),
    "thin-floors": Recipe(2, (8, 16), (0.1, 0.35, 0.35, 0.15, 0.05), (0.3, 0.4, 0.3), thin=0.7, wide=0.6, walk=0.1, stay_level=0.3, drop=0.9),
    "everything": Recipe(2, (8, 18), (0.12, 0.33, 0.3, 0.17, 0.08), (0.3, 0.35, 0.35), thin=0.3, wide=0.5, walk=0.1, stay_level=0.5, drop=0.6),
}


@dataclass(frozen=True)
class Platform:
    row: int        # the row he stands on, up from the bottom of the stage
    column: int     # its left end
    floor: Floor

    def cells(self):
        return {(self.row - down, self.column + across) for down in range(self.floor.height) for across in range(self.floor.width)}

    def end(self, way):
        """The block at its end in the direction of travel."""
        return Block(self.row, self.column + self.floor.width - 1 if way > 0 else self.column)


@dataclass(frozen=True)
class Step:
    kind: str       # jump, walk or drop; the last step of a level is "door": a walk into the exit door
    way: int        # 1 going right, -1 going left
    here: Block     # the block he leaves
    there: Block    # the block he arrives on
    size: str = ""  # for a jump: short, medium or long

    @property
    def up(self):
        return self.there.row - self.here.row

    @property
    def columns(self):
        return ((self.there.column - self.here.column) * self.way) % COLUMNS


@dataclass(frozen=True)
class Level:
    kind: str
    seed: int
    screens: int
    platforms: tuple   # in the order they are reached; the last is the exit door, which is not stood on
    steps: tuple       # one for each platform after the first, in order; the last is the walk into the door
    scenery: tuple = ()   # walls and decoration: drawn, never stood on as part of the way, never paid for

    @property
    def floors(self):
        return self.platforms[:-1]


def sizes(up, way):
    """Which distances, in columns from left edge to left edge, count as a short, a medium and a long jump.

    At the same height or one row down, one or two columns is a walk and not a jump, so the nearest such
    jump is three. The furthest two are long when there are four or more distances to choose from, and the
    nearest is short.
    """
    furthest = REACH[up][1 if way < 0 else 2]
    all_of_them = list(range(3 if up <= 0 else 1, furthest + 1))
    long = all_of_them[-2:] if len(all_of_them) >= 4 else all_of_them[-1:]
    short = all_of_them[:1] if len(all_of_them) >= 3 else []
    return {SHORT: short, MEDIUM: [columns for columns in all_of_them if columns not in short + long], LONG: long}


def _apart(a, b):
    return min((a - b) % COLUMNS, (b - a) % COLUMNS)


def _crowds(one, other_cells):
    """Is anything in the room a platform needs: a block all round it, and Pit's height above it?"""
    lowest, highest = one.row - one.floor.height, one.row + BODY_ROWS
    columns = {(one.column + along) % COLUMNS for along in range(-1, one.floor.width + 1)}
    return any(lowest <= row <= highest and column in columns for row, column in other_cells)


def _near(one, other):
    """Are two platforms in each other's room?"""
    return _crowds(one, other.cells()) or _crowds(other, one.cells())


def _corridor(step, ends):
    """The space a step passes through: the columns from one block to the other, and some rows above them."""
    columns = {(step.here.column + step.way * along) % COLUMNS for along in range(-1, step.columns + 2)}
    if step.kind == DROP:
        return columns, step.there.row + 1, step.here.row + 2, ends
    head_room = HEAD_ROOM_ROWS if step.kind == JUMP else 3
    return columns, min(step.here.row, step.there.row) + 1, step.here.row + head_room, ends


def _inside(platform, corridor):
    columns, lowest, highest, ends = corridor
    return platform not in ends and any(column in columns and lowest <= row <= highest for row, column in platform.cells())


def _pick_floor(random, recipe, thin=None, flat_only=False, at_least=1):
    thin = random.random() < recipe.thin if thin is None else thin
    choices = [floor for floor in FLOORS if floor.thin == thin and floor.width >= at_least and (floor.height == 1 or not flat_only)]
    block = random.choice(sorted({floor.block for floor in choices}))
    choices = [floor for floor in choices if floor.block == block]
    wanted = [floor for floor in choices if (floor.width > 1) == (random.random() < recipe.wide)]
    return (wanted or choices)[random.integers(len(wanted or choices))]


def _placed(row, end_column, way, floor):
    """A platform whose end nearest the traveller is at this column; None if it would run off the screen."""
    column = end_column if way > 0 else end_column - floor.width + 1
    if column < 0 or column + floor.width > COLUMNS or row % ROWS < floor.height - 1:
        return None
    return Platform(row, column, floor)


def make_level(kind, seed):
    """The level for a kind and a seed. Raises ValueError if this seed does not give one."""
    if kind == "no-fall":
        return _make_no_fall(kind, seed)
    if kind in ("cave", "low-cave"):
        return _make_cave(kind, seed)
    if kind == "chute":
        return _make_chute(kind, seed)
    if kind == "up-through":
        return _make_up_through(kind, seed)
    if kind == "composite":
        return _make_composite(kind, seed)
    if kind == "upper":
        return _make_upper(kind, seed)
    if kind == "endurance":
        return _make_upper(kind, seed, screens=ENDURANCE_SCREENS, key=ENDURANCE_KEY,
                           min_row=42, min_platforms=12, max_segments=11)
    if kind == "gauntlet":
        return _make_upper(kind, seed, screens=GAUNTLET_SCREENS, key=GAUNTLET_KEY,
                           min_row=42, min_platforms=12, max_segments=11, include_cave_band=True)
    if kind == "steps":
        return _make_upper(kind, seed, screens=STEPS_SCREENS, key=STEPS_KEY,
                           min_row=26, min_platforms=9, max_segments=8,
                           include_cave_band=True, include_step_ups=True)
    if kind == "alcove":
        return _make_upper(kind, seed, screens=ALCOVE_SCREENS, key=ALCOVE_KEY,
                           min_row=26, min_platforms=9, max_segments=8,
                           include_cave_band=True, include_step_ups=True, include_alcoves=True)
    if kind == "marathon":
        return _make_marathon(kind, seed)
    if kind == "pillars":
        return _make_pillars(kind, seed)
    if kind == "breakout":
        return _make_breakout(kind, seed)
    if kind in SHAPES:
        return _make_shaped(kind, seed)
    recipe = RECIPES[kind]
    random = np.random.default_rng([sorted(RECIPES).index(kind), seed])
    top = recipe.screens * ROWS
    length = int(random.integers(recipe.steps[0], recipe.steps[1] + 1))

    # The first floor is never thin so random crouch inputs at spawn do not immediately drop off the bottom.
    first_floor = _pick_floor(random, recipe, thin=False)
    first = Platform(START_ROW, START_COLUMN - int(random.integers(min(first_floor.width, START_COLUMN + 1))), first_floor)
    platforms, steps, corridors = [first], [], []
    direction = int(random.choice((-1, 1)))
    stuck = 0

    def fits(new, step, before):
        if not (new.row - new.floor.height + 1 >= 1 and new.row <= top - (1 if step.kind == DOOR else CEILING_ROWS)):
            return False
        corridor = _corridor(step, (before, new))
        if any(_near(new, old) for old in platforms if old is not before):
            return False
        if any(_inside(old, corridor) for old in platforms) or any(_inside(new, old) for old in corridors):
            return False
        platforms.append(new)
        steps.append(step)
        corridors.append(corridor)
        return True

    def take_back(how_many):
        for _ in range(min(how_many, len(platforms) - 1)):
            platforms.pop()
            steps.pop()
            corridors.pop()

    while not steps or steps[-1].kind != DOOR:
        here = platforms[-1]
        last = len(steps) >= length or here.row >= top - CEILING_ROWS - 3   # the next platform is the one the door stands on
        for attempt in range(60):
            way = -direction if random.random() < recipe.turn else direction
            # Down through a thin floor, onto a platform that reaches on past it.
            if not last and here.floor.thin and (not steps or steps[-1].kind != DROP) and attempt < 20 and random.random() < recipe.drop:
                floor = _pick_floor(random, recipe, flat_only=True, at_least=3)
                for way in (direction, -direction):
                    leave = here.end(way)
                    for rows in random.permutation(DROP_ROWS):
                        new = _placed(here.row - int(rows), leave.column, way, floor)
                        if platforms[-1] is here and new and fits(new, Step(DROP, way, leave, Block(new.row, leave.column)), here):
                            direction = way
                if platforms[-1] is not here:
                    break
                continue
            level_before = bool(steps) and steps[-1].up == 0 and steps[-1].kind != DROP
            leave = here.end(way)
            if random.random() < recipe.walk:
                up, columns, size, step_kind = int(random.choice((0, 0, 0, -1))), int(random.choice((1, 2))), "", WALK
            else:
                up = 0 if level_before and random.random() < recipe.stay_level else int(random.choice(RISES, p=recipe.rise))
                size = str(random.choice((SHORT, MEDIUM, LONG), p=recipe.size))
                distances = sizes(up, way)[size]
                if not distances:
                    continue
                columns, step_kind = int(random.choice(distances)), JUMP
            floor = _pick_floor(random, recipe, thin=False, flat_only=True, at_least=3) if last else _pick_floor(random, recipe)
            new = _placed(here.row + up, (leave.column + way * columns) % COLUMNS, way, floor)
            if new is None or (step_kind == WALK and columns == 1 and up == 0 and new.floor.block == here.floor.block):
                continue
            if not fits(new, Step(step_kind, way, leave, new.end(-way), size), here):
                continue
            direction = way
            if not last:
                break
            # The exit door stands on the far end of the last platform, and he walks into its side.
            far = new.end(way)
            door = Platform(new.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
            if fits(door, Step(DOOR, way, Block(new.row, far.column - way), far), new):
                break
            take_back(1)
        else:
            # Nowhere to go from here: take back the last few platforms and try another way.
            stuck += 1
            if stuck > 2000:
                raise ValueError(f"{kind} seed {seed}: could not finish the level")
            take_back(3)
    return Level(kind, seed, recipe.screens, tuple(platforms), tuple(steps))


# Stage-like walled levels requiring horizontal traversal, 1-block dips, and climbs.
# Stage 1 wraps round from one side to the other, so walls stand at both edges: every block that holds Pit also
# stops him from the side and from below (log run 64). Scenery (columns, bushes) is drawn and lets him through.
WALLS = (Floor(0x08, 1, 4, 0x53, 0, False),)                   # a column of block 53, four high
DIP_FLOORS = (Floor(0x0E, 2, 1, 0x5B, 1, False),)   # the low step at the far end: one row tall, or it reaches into the head room below
# Floors for the way across: every flat floor of the first world that holds him, and the two-block one, so that any
# length but one block can be filled exactly.
ACROSS_FLOORS = tuple(floor for floor in FLOORS if not floor.thin and floor.height == 1 and floor.width >= 3) + DIP_FLOORS
# Switchback low floor (4 blocks wide so the 1-block step down cannot be skipped by jumping directly).
# On two blocks the ledge was 3 columns from the end of the run, and he could jump straight onto it (log run 68);
# on four it is 5 columns away, past the reach of a jump two rows up, so he has to go down onto the low floor first.
LOW_FLOORS = tuple(floor for floor in FLOORS if not floor.thin and floor.height == 1 and floor.width == 4)
LEDGES = (Floor(0x0E, 2, 1, 0x5B, 1, False),)   # two blocks by the wall: on one block, with the wall behind him, he could
                                                # not make the jump back up and the other way (log run 64)
# Columns and bushes (log run 49). Piece 15 (block 30, a dark red thicket) is left out: Pit inside it could not walk
# out of it (log run 64), though walking into a stack of it from the side let him through.
SCENERY = (Floor(0x0C, 1, 3, 0x0A, 2, False), Floor(0x0D, 1, 4, 0x0A, 2, False), Floor(0x14, 2, 1, 0x13, 1, False),
           Floor(0x1E, 1, 1, 0x13, 1, False))
WALL_COLUMNS = (0, COLUMNS - 1)


@dataclass(frozen=True)
class Shape:
    """A stage-like kind of level, built by its own function rather than from a recipe."""
    key: int         # mixed with the seed for the random numbers: each kind its own, never changed
    screens: int
    holes: float     # between two floors on the way across, how often there is a one-block hole to walk over; the rest
                     # touch. No gaps to jump: a jump needs five rows of head room, and the next row is five rows up
    scenery: float   # how many floors in ten have a column or a bush on them
    thin: float = 0.0   # how many floors in ten, from the third row up, are thin: a crouch drops him to a row below


SHAPES = {
    "switchback": Shape(100, 2, holes=0.4, scenery=0.4),
    # Walled levels with continuous solid/thin floors and no bottomless fall pits.
    "no-fall": Shape(101, 2, holes=0.0, scenery=0.4, thin=0.35),
}


def _fill(random, room, last_block, holes, last_at_least=1):
    """Floors to cover exactly `room` more columns: a list of (gap before it, floor), in order. A gap of 1 is a floor
    that touches the one before; 2 is a one-block hole to walk over. Touching floors are of different blocks, so
    the eye can tell them apart. Random, and searched to the end, so it never stops one or two blocks short."""
    if room == 0:
        return []
    gaps = (1,) if holes == 0 else (2, 1) if random.random() < holes else (1, 2)
    for gap in gaps:
        for floor in random.permutation(ACROSS_FLOORS):
            left = room - gap - floor.width + 1
            if left < 0 or (gap == 1 and floor.block == last_block) or (left == 0 and floor.width < last_at_least):
                continue
            rest = _fill(random, left, floor.block, holes, last_at_least)
            if rest is not None:
                return [(gap, floor)] + rest
    return None


def _fitter(top, platforms, steps, corridors, why):
    """fits(new, step, before): add a platform and the step onto it to the lists, if it has room; or say why not in why[0]."""
    def fits(new, step, before):
        if new is None:
            why[0] = "off the side of the screen, or across the edge of a screen"
        elif not (new.row - new.floor.height + 1 >= 1 and new.row <= top - (1 if step.kind == DOOR else CEILING_ROWS)):
            why[0] = f"row {new.row} is too low or too high"
        elif any(column in WALL_COLUMNS for _, column in new.cells()):
            why[0] = "in a wall"
        else:
            corridor = _corridor(step, (before, new))
            crowded = [old for old in platforms if old is not before and _near(new, old)]
            in_the_way = [old for old in platforms if _inside(old, corridor)]
            in_a_path = [index for index, old in enumerate(corridors) if _inside(new, old)]
            if crowded or in_the_way or in_a_path:
                why[0] = (f"too near a platform at row {crowded[0].row}" if crowded else
                          f"a platform at row {in_the_way[0].row} is in the way" if in_the_way else
                          f"in the path of step {in_a_path[0] + 1}")
            else:
                why[0] = ""
        if why[0]:
            return False
        platforms.append(new)
        steps.append(step)
        corridors.append(corridor)
        return True
    return fits


def _dress(random, shape, top, platforms):
    """The walls at both edges, and columns and bushes on some of the floors: the level's scenery."""
    scenery = []
    taken = {cell for platform in platforms for cell in platform.cells()}
    for screen in range(shape.screens):   # the walls, four rows at a time, each kept inside its screen
        for wall_row in (3, 7, 11, 14):
            for column in WALL_COLUMNS:
                scenery.append(Platform(screen * ROWS + wall_row, column, WALLS[0]))
    for platform in platforms[:-1]:
        if platform.floor in ACROSS_FLOORS and random.random() < shape.scenery:
            things = [thing for thing in SCENERY if thing.width <= platform.floor.width]
            thing = things[random.integers(len(things))]
            column = platform.column + int(random.integers(platform.floor.width - thing.width + 1))
            piece = Platform(platform.row + thing.height, column, thing)
            cells = piece.cells()
            if piece.row % ROWS >= thing.height - 1 and piece.row < top and not cells & taken:
                scenery.append(piece)
                taken |= cells
    return tuple(scenery)


THIN_BY_WIDTH = {width: tuple(floor for floor in FLOORS if floor.thin and floor.width == width) for width in (2, 4)}
NO_FALL_SPANS = ((1, 14), (3, 10), (5, 12), (3, 10), (5, 12))   # each row's columns, as drawn going right first
NO_FALL_APART = 5   # rows from one floor to the next: room to stand and to jump, and a floor under every jump


def _make_no_fall(kind, seed):
    """A level with nothing to fall to his death into. A solid ground floor from wall to wall; above it, four rows of
    floors going back and forth, each reached by a jump straight up onto a two-block step at the end of the row
    below and a jump up and back onto it. Every row has a floor under it, down to the ground, so a crouch on a thin
    floor or a missed jump costs time and never a life. He begins at the left, so the ground always goes right."""
    shape = SHAPES[kind]
    random = np.random.default_rng([shape.key, seed])
    top = shape.screens * ROWS
    mirror = False   # he always begins at the left of the ground, so the level is never mirrored
    platforms, steps, corridors, why = [], [], [], [""]
    fits = _fitter(top, platforms, steps, corridors, why)

    def column(drawn):   # a column as drawn going right first, in the level as made
        return COLUMNS - 1 - drawn if mirror else drawn

    def lay_row(index, way, near_end, plan, arrive):
        """Place a row's floors, starting at its near end. `arrive` makes the step onto the first one."""
        row = START_ROW + NO_FALL_APART * index
        end = near_end - way
        for count, (gap, floor) in enumerate(plan):
            new = _placed(row, end + way * gap, way, floor)
            if count == 0 and index == 0:
                if new is None or not (new.column <= START_COLUMN < new.column + floor.width):
                    raise ValueError(f"{kind} seed {seed}: the ground does not start under him")
                platforms.append(new)
            else:
                here = platforms[-1]
                step = arrive(new) if count == 0 else Step(WALK, way, here.end(way), new.end(-way) if new else here.end(way))
                if not fits(new, step, here):
                    raise ValueError(f"{kind} seed {seed}: row {index + 1} does not fit ({why[0]})")
            end = new.column + floor.width - 1 if way > 0 else new.column

    def plan_for(index, width):
        # The top row's last floor holds the door; the ground's runs under the first step, which a join must not.
        plan = _fill(random, width, None, 0.0, 3 if index == len(NO_FALL_SPANS) - 1 else 4 if index == 0 else 1)
        if plan is None:
            raise ValueError(f"{kind} seed {seed}: row {index + 1} cannot be filled")
        if index >= 2:   # thin floors from the third row up; never two of the same block touching
            last = None
            for place, (gap, floor) in enumerate(plan):
                thin = [one for one in THIN_BY_WIDTH.get(floor.width, ()) if one.block != last]
                if thin and random.random() < shape.thin:
                    plan[place] = (gap, thin[random.integers(len(thin))])
                last = plan[place][1].block
        return plan

    for index, (left, right) in enumerate(NO_FALL_SPANS):
        drawn_way = 1 if index % 2 == 0 else -1
        way = -drawn_way if mirror else drawn_way
        near = column(left if drawn_way > 0 else right)
        if index == 0:
            arrive = None
        else:
            # Up from the end of the row below: straight up onto a two-block step, then up and back onto this row.
            below = platforms[-1]
            leave = Block(below.row, column(12 if drawn_way < 0 else 3))
            step_floor = DIP_FLOORS[0]
            step_at = _placed(below.row + 3, column(13 if drawn_way < 0 else 2), -way, step_floor)
            if not fits(step_at, Step(JUMP, -way, leave, step_at.end(way) if step_at else leave, SHORT), below):
                raise ValueError(f"{kind} seed {seed}: no room for the step up to row {index + 1} ({why[0]})")
            off = step_at.end(way)   # he jumps on from the step's end nearest the new row
            columns = ((near - off.column) * way) % COLUMNS
            size = next((name for name, reach in sizes(NO_FALL_APART - 3, way).items() if columns in reach), MEDIUM)

            def arrive(new, off=off, size=size, way=way):
                return Step(JUMP, way, off, new.end(-way) if new else off, size)
        lay_row(index, way, near, plan_for(index, right - left + 1), arrive)

    # The exit door on the far end of the top row.
    here = platforms[-1]
    far = here.end(way)
    door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
    if not fits(door, Step(DOOR, way, Block(here.row, far.column - way), far), here):
        raise ValueError(f"{kind} seed {seed}: no room for the door ({why[0]})")
    rows = [platform for platform in platforms if platform.row % NO_FALL_APART == START_ROW % NO_FALL_APART]   # not the steps
    return Level(kind, seed, shape.screens, tuple(platforms), tuple(steps), _dress(random, shape, top, rows))


def death_falls(level):
    """Ways a no-fall level would let him fall to his death: a column with no solid ground at the bottom, a gap in a
    wall, or a floor below the ground. An empty list means there are none."""
    problems = []
    ground_row = min(platform.row for platform in level.floors)
    if ground_row != START_ROW:
        problems.append(f"a floor at row {ground_row}, below the ground")
    ground = {column for platform in level.floors if platform.row == ground_row and not platform.floor.thin
              for _, column in platform.cells() if _ == ground_row}
    holes = [column for column in range(1, COLUMNS - 1) if column not in ground]
    if holes:
        problems.append(f"no solid ground under columns {holes}")
    walls = {cell for piece in level.scenery if piece.floor in WALLS for cell in piece.cells()}
    gaps = [(row, column) for column in WALL_COLUMNS for row in range(level.screens * ROWS) if (row, column) not in walls]
    if gaps:
        problems.append(f"{len(gaps)} gaps in the walls, the first at row {gaps[0][0]}, column {gaps[0][1]}")
    return problems


def _make_shaped(kind, seed):
    """A stage-like level: walls at both edges; along a row of floors from one side to the other; a step down onto
    a low floor near the far wall; a jump straight up onto a ledge by the wall; a jump back up onto the next row
    of floors, which goes back the other way. Until the top, where the last floor has the exit door."""
    shape = SHAPES[kind]
    random = np.random.default_rng([shape.key, seed])
    top = shape.screens * ROWS
    platforms, steps, corridors = [], [], []

    why = [""]   # why the last piece that did not fit did not fit, for the error message
    fits = _fitter(top, platforms, steps, corridors, why)

    def floor_across(room):
        choices = [floor for floor in ACROSS_FLOORS if floor.width <= room]
        return choices[random.integers(len(choices))] if choices else None

    # The first floor holds the block he begins on, against the left wall.
    first = Platform(START_ROW, 1, floor_across(8))
    platforms.append(first)
    way = 1
    while True:
        here = platforms[-1]
        # Along the row, to a few blocks short of the far wall.
        far_end = COLUMNS - 1 - 7 if way > 0 else 7   # room beyond for the low floor (4) and the ledge (2), inside the wall
        reached = here.column + here.floor.width - 1 if way > 0 else here.column
        last_row = here.row + 7 > top - CEILING_ROWS   # no room for another round above: this row has the exit door
        plan = _fill(random, (far_end - reached) * way, here.floor.block, shape.holes, 3 if last_row else 1)
        if plan is None:
            raise ValueError(f"{kind} seed {seed}: the way across cannot reach its end")
        for gap, floor in plan:
            leave = here.end(way)
            new = _placed(here.row, leave.column + way * gap, way, floor)
            if not fits(new, Step(WALK, way, leave, new.end(-way) if new else leave), here):
                raise ValueError(f"{kind} seed {seed}: a floor on the way across does not fit ({why[0]})")
            here = new
        # The last floor of the run, with the exit door, once there is no room for another round.
        if last_row:
            far = here.end(way)
            door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
            if not fits(door, Step(DOOR, way, Block(here.row, far.column - way), far), here):
                raise ValueError(f"{kind} seed {seed}: no room for the door ({why[0]})")
            break
        # Down a little, onto the low floor near the far wall.
        down = 1   # one row: two would bring the next row's low floor into this row's head room
        leave = here.end(way)
        dip = _placed(here.row - down, leave.column + way, way, LOW_FLOORS[random.integers(len(LOW_FLOORS))])
        if not fits(dip, Step(WALK, way, leave, dip.end(-way) if dip else leave), here):
            raise ValueError(f"{kind} seed {seed}: no room to step down ({why[0]})")
        # Straight up onto a ledge by the wall, three rows above the low floor.
        ledge_floor = LEDGES[random.integers(len(LEDGES))]
        leave = dip.end(way)
        ledge = _placed(dip.row + 3, leave.column + way, way, ledge_floor)
        if not fits(ledge, Step(JUMP, way, leave, ledge.end(-way) if ledge else leave, SHORT), dip):
            raise ValueError(f"{kind} seed {seed}: no room for the ledge ({why[0]})")
        # Back up and back the other way, onto the next row of floors.
        way = -way
        leave = ledge.end(way)
        for attempt in range(40):
            up = 3   # three rows, so the next row's low floor stays clear of this row's head room
            size = str(random.choice((SHORT, MEDIUM, LONG)))
            distances = sizes(up, way)[size]
            if not distances:
                continue
            columns = int(random.choice(distances))
            # The floor he lands on is chosen so that the rest of the way across can be filled exactly.
            landing_end = leave.column + way * columns
            far_end = COLUMNS - 1 - 7 if way > 0 else 7
            usable = [floor for floor in ACROSS_FLOORS
                      if (far_end - (landing_end + way * (floor.width - 1))) * way in (0,) + tuple(range(4, COLUMNS))]
            if not usable:
                continue
            new = _placed(ledge.row + up, landing_end, way, usable[random.integers(len(usable))])
            if fits(new, Step(JUMP, way, leave, new.end(-way) if new else leave, size), ledge):
                break
        else:
            raise ValueError(f"{kind} seed {seed}: no way back up from the ledge ({why[0]})")

    scenery = _dress(random, shape, top, platforms)
    return Level(kind, seed, shape.screens, tuple(platforms), tuple(steps), scenery)


# Cave levels: solid overhead ceiling layers 4-5 rows apart with randomized upward gaps. Stage 1 has a solid block
# overhead at ~25% of standing positions vs ~5% in the initial 7 kinds. A cave is layers of floor 4 or 5 rows apart, each filling the width between the walls but for the gap he
# came up through, so each layer is the roof over the one below. On each layer he walks 2 to 12 or so blocks, left or
# right, away from the gap he came up through; then jumps up onto a small ledge, and up again through a gap in the
# next layer. Gap locations and travel directions are randomized so the policy learns general overhead navigation. The rest of each layer is dead ends.
CAVE_KEY = 102   # mixed with the seed for the random numbers; never changed
CAVE_SCREENS = 2
CAVE_APART = (4, 5)          # rows from one layer to the next: the roof is 3 or 4 boxes above his feet
CAVE_MORE = (0, 10)          # how many columns of floor follow the one he lands on, before the way up
CAVE_FLOORS = tuple(floor for floor in FLOORS if not floor.thin and floor.height == 1) + DIP_FLOORS   # widths 1 to 8
CAVE_UP_ROOM = 4             # columns kept free ahead for the way up: a jump of 1 or 2, and a ledge of 2
CAVE_TURN = 7                # the way up is at least this many columns from the wall behind him, so that after he turns
                             # round the next layer has room for its own way up
# Low-cave levels: caves with low overhead roof strips immediately above walkable floor. Caves made
# the same way, with two changes. (1) Over some layers (in practice the bottom one, in about 3 levels of 4), a strip of solid blocks 2 to 6 columns long in
# the row right over his head, above floor he walks along, never over a jump: he has to walk out from under it to
# the way up, as at 123 pixels on the real stage 1 (log run 86). (2) The walk along each layer varies: from the
# fewest columns that leave room for the way up, to 3 more (in "cave" it nearly always ran to the wall's limit).
LOW_CAVE_KEY = 103   # mixed with the seed; never changed. "cave" keeps CAVE_KEY, so its levels are unchanged
LOW_ROOF_SHARE = 0.75  # tried on this share of layers; in practice only the bottom layer has room for one: the
                       # higher layers are 3 or 4 columns, all under the room kept clear for the jumps (log run 87)
LOW_ROOF_COLUMNS = (2, 6)
LOW_ROOF_ROW = 3     # rows above the floor: Pit is 2 rows tall, so this is the row right over his head
CAVE_BUSHES = tuple(thing for thing in SCENERY if thing.height == 1)   # bushes only: a column would reach the roof


def _room_ahead(platform, way):
    """Columns between this platform's far end and the wall, in the direction of travel."""
    return COLUMNS - 2 - (platform.column + platform.floor.width - 1) if way > 0 else platform.column - 1


def _cover(random, room, last_block):
    """Floors that touch one another and cover exactly `room` columns, neighbours of different blocks; None if none do."""
    if room == 0:
        return []
    for floor in random.permutation(CAVE_FLOORS):
        if floor.width <= room and floor.block != last_block:
            rest = _cover(random, room - floor.width, floor.block)
            if rest is not None:
                return [floor] + rest
    return None


def _make_cave(kind, seed):
    low = kind == "low-cave"
    random = np.random.default_rng([LOW_CAVE_KEY if low else CAVE_KEY, seed])
    top = CAVE_SCREENS * ROWS
    platforms, steps, corridors = [], [], []
    why = [""]
    fits = _fitter(top, platforms, steps, corridors, why)
    wide = [floor for floor in CAVE_FLOORS if floor.width >= 2]
    platforms.append(Platform(START_ROW, 1, wide[random.integers(len(wide))]))   # he begins on its second block
    way = 1   # he begins near the left wall
    while True:
        here = platforms[-1]
        apart = int(random.choice(CAVE_APART))
        last_layer = here.row + apart > top - CEILING_ROWS
        # Along the layer, away from where he came up.
        more = int(random.integers(CAVE_MORE[0], CAVE_MORE[1] + 1))
        if last_layer:   # far enough from the jump up that the door is clear of it
            more = max(more, 4)
        else:
            wall_behind = 1 if way > 0 else COLUMNS - 2
            needed = max(0, CAVE_TURN - abs(here.end(way).column - wall_behind))
            more = needed + int(random.integers(0, 4)) if low else max(more, needed)
        while more > 0:
            room = min(_room_ahead(here, way) - (2 if last_layer else CAVE_UP_ROOM), more) + (2 if last_layer else CAVE_UP_ROOM)
            choices = [floor for floor in CAVE_FLOORS if floor.width <= room - (2 if last_layer else CAVE_UP_ROOM)
                       and floor.block != here.floor.block and (floor.width >= 3 or not last_layer)]
            if not choices:
                break
            leave = here.end(way)
            new = _placed(here.row, leave.column + way, way, choices[random.integers(len(choices))])
            if not fits(new, Step(WALK, way, leave, new.end(-way) if new else leave), here):
                raise ValueError(f"{kind} seed {seed}: a floor along the layer does not fit ({why[0]})")
            here = new
            more -= new.floor.width
        if last_layer:   # the exit door on the far block of this layer's last floor
            if here.floor.width < 3:   # as switchback's last floor: the door clear of the walk onto it
                raise ValueError(f"{kind} seed {seed}: the last floor is too narrow for the door")
            far = here.end(way)
            door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
            if not fits(door, Step(DOOR, way, Block(here.row, far.column - way), far), here):
                raise ValueError(f"{kind} seed {seed}: no room for the door ({why[0]})")
            break
        # Up onto a ledge ahead, then back up through the gap onto the next layer, which he walks along the other
        # way. The landing is clear of the first jump's head room, so it is at least 2 columns back past where he
        # left the floor.
        for attempt in range(300):
            rise = apart - 2
            leave = here.end(way)
            out = [columns for columns in range(1, REACH[rise][1 if way < 0 else 2] + 1) if columns <= 2]
            ahead = int(random.choice(out))
            ledge = _placed(here.row + rise, leave.column + way * ahead, way, LEDGES[0])
            then = -way
            back = [columns for columns in range(ahead + 2, REACH[2][1 if then < 0 else 2] + 1)]
            if ledge is None or not back:
                continue
            off = ledge.end(then)
            landing = _placed(ledge.row + 2, off.column + then * int(random.choice(back)), then,
                              wide[random.integers(len(wide))])
            surely_last = ledge.row + 2 + min(CAVE_APART) > top - CEILING_ROWS
            if landing is None or _room_ahead(landing, then) < (2 if surely_last else CAVE_UP_ROOM):
                continue
            kept = len(platforms)
            if not fits(ledge, Step(JUMP, way, leave, ledge.end(-way), SHORT if ahead == 1 else MEDIUM), here):
                continue
            if fits(landing, Step(JUMP, then, off, landing.end(-then), "long" if back[-1] == (off.column - landing.end(-then).column) * -then else MEDIUM), ledge):
                way = then
                break
            del platforms[kept:], steps[kept - 1:], corridors[kept - 1:]
        else:
            raise ValueError(f"{kind} seed {seed}: no way up from the layer at row {here.row} ({why[0]})")

    # The rest of each layer: dead ends, filling the width between the walls but for the ways up through it.
    scenery = []
    for screen in range(CAVE_SCREENS):
        for wall_row in (3, 7, 11, 14):
            for column in WALL_COLUMNS:
                scenery.append(Platform(screen * ROWS + wall_row, column, WALLS[0]))
    taken = {cell for platform in platforms for cell in platform.cells()}
    layer_rows = sorted({platform.row for platform in platforms[:-1] if platform.floor is not LEDGES[0]})
    for row in layer_rows:
        free = [column for column in range(1, COLUMNS - 1) if (row, column) not in taken and not any(
            column in columns and lowest <= row <= highest for columns, lowest, highest, _ in corridors)]
        runs = [[free[0]]] if free else []
        for column in free[1:]:
            if column == runs[-1][-1] + 1:
                runs[-1].append(column)
            else:
                runs.append([column])
        for run in runs:
            left_of = next((p.floor.block for p in platforms if (row, run[0] - 1) in p.cells()), None)
            plan = _cover(random, len(run), left_of)
            if plan is None:
                raise ValueError(f"{kind} seed {seed}: a dead end at row {row} cannot be filled")
            column = run[0]
            for floor in plan:
                scenery.append(Platform(row, column, floor))
                taken |= scenery[-1].cells()
                column += floor.width
    if low:   # strips of roof right over his head, above floor he walks along, never over a jump or the door
        blocking = [corridor for corridor, step in zip(corridors, steps) if step.kind != WALK]
        for row in layer_rows:
            if random.random() >= LOW_ROOF_SHARE:
                continue
            roof = row + LOW_ROOF_ROW
            under = sorted({column for platform in platforms[:-1] if platform.floor is not LEDGES[0]
                            for r, column in platform.cells() if r == row})
            allowed = [column for column in under if (roof, column) not in taken and not any(
                column in columns and lowest <= roof <= highest for columns, lowest, highest, _ in blocking)]
            runs = []
            for column in allowed:
                if runs and column == runs[-1][-1] + 1:
                    runs[-1].append(column)
                else:
                    runs.append([column])
            runs = [run for run in runs if len(run) >= LOW_ROOF_COLUMNS[0]]
            if not runs:
                continue
            run = runs[random.integers(len(runs))]
            length = int(random.integers(LOW_ROOF_COLUMNS[0], min(LOW_ROOF_COLUMNS[1], len(run)) + 1))
            column = run[int(random.integers(len(run) - length + 1))]
            for floor in _cover(random, length, None):
                scenery.append(Platform(roof, column, floor))
                taken |= scenery[-1].cells()
                column += floor.width
    for platform in platforms[:-1]:   # bushes on some floors of the way, which he passes in front of
        if random.random() < 0.3:
            thing = CAVE_BUSHES[random.integers(len(CAVE_BUSHES))]
            if thing.width <= platform.floor.width and platform.floor.height == 1:
                piece = Platform(platform.row + 1, platform.column + int(random.integers(platform.floor.width - thing.width + 1)), thing)
                if not piece.cells() & taken:
                    scenery.append(piece)
                    taken |= piece.cells()
    return Level(kind, seed, CAVE_SCREENS, tuple(platforms), tuple(steps), tuple(scenery))


# Chute levels: narrow walled shafts (2-3 blocks wide) with alternating ledges 3 rows apart. A shaft
# 2 or 3 blocks wide between two walls, with small ledges on alternate sides, 3 rows apart: to climb it he jumps up and
# across to the other side every time, turning round with a wall beside him. Varied, not copied from stage 1 (D-032):
# where the shaft stands, its width, how many ledges, the ledges' widths, the walls' block, and whether he goes in from
# the near side or walks under the shaft to the far side. Ledges are 3 rows apart because that is the most he climbs
# in one jump and it keeps the ledge on the same side 6 rows up, clear of the 5 rows kept free over every jump.
CHUTE_KEY = 104             # mixed with the seed; never changed
CHUTE_SCREENS = 2
CHUTE_UP = 3                # rows from one ledge to the next, on the other side
CHUTE_WALLS_FROM = 6        # rows above the ground where the shaft's walls begin: room to walk to it and jump in
CHUTE_WALL_BLOCKS = tuple(floor for floor in FLOORS if not floor.thin and floor.width == 1 and floor.height == 1)
# The ledges are thin floors, as in stage 1's chute (rows 82 to 105 of its map: 1-block thin floors on alternate
# sides, 3 rows apart, in a shaft 2 wide): he jumps up through the one above. Solid ledges could not be climbed: 18 of
# the first 20 failed at the jump up and across (log run 91; on one block with a wall behind him, log run 64).
CHUTE_LEDGES = {1: tuple(floor for floor in FLOORS if floor.thin and floor.width == 1),
                2: tuple(floor for floor in FLOORS if floor.thin and floor.width == 2)}


def _make_chute(kind, seed):
    random = np.random.default_rng([CHUTE_KEY, seed])
    top = CHUTE_SCREENS * ROWS
    for attempt in range(100):
        platforms, steps, corridors = [], [], []
        why = [""]
        fits = _fitter(top, platforms, steps, corridors, why)
        width = int(random.choice((2, 3)))
        left = int(random.integers(5, COLUMNS - 1 - width - 4 + 1))   # the shaft's first column; room for floors either side
        right = left + width - 1
        ledges = int(random.integers(4, 7))
        far_side = random.random() < 0.5    # go in from the right of the shaft, walking under it
        wall = CHUTE_WALL_BLOCKS[random.integers(len(CHUTE_WALL_BLOCKS))]
        # The ground, from the left wall to the place he jumps in from.
        entry = right + 1 if far_side else left - 1
        here = Platform(START_ROW, 1, CAVE_FLOORS[0])   # replaced below by floors that reach the entry exactly
        plan = _cover(random, entry, None)
        if plan is None:
            continue
        column, ok = 1, True
        for floor in plan:
            new = Platform(START_ROW, column, floor)
            if not platforms:
                platforms.append(new)
            elif not fits(new, Step(WALK, 1, here.end(1), new.end(-1)), here):
                ok = False
                break
            here, column = new, column + floor.width
        if not ok or platforms[0].column + platforms[0].floor.width - 1 < START_COLUMN:
            continue
        # Up the shaft: the first ledge on the side he comes in from, then alternate sides.
        side = 1 if far_side else -1    # -1 the left side of the shaft, 1 the right
        way = -1 if far_side else 1
        for number in range(ledges):
            ledge_width = 1 if width == 2 else int(random.choice((1, 2)))
            choices = CHUTE_LEDGES[ledge_width]
            floor = choices[random.integers(len(choices))]
            column = left if side < 0 else right - floor.width + 1
            ledge = Platform(START_ROW + CHUTE_UP * (number + 1), column, floor)
            leave = here.end(1) if number == 0 else here.end(way)   # the ground was laid going right, up to the entry
            if not fits(ledge, Step(JUMP, way, leave, ledge.end(-way), SHORT), here):
                ok = False
                break
            here, side = ledge, -side
            way = side   # the next ledge is on the other side: he jumps towards it
        if not ok:
            continue
        # Out over the wall at the top, onto a floor that leads away from the shaft to the door.
        out_way = 1 if side < 0 else -1          # the side the last ledge is on is -side; he jumps out that way
        out_way = -out_way
        room = (COLUMNS - 2 - right - 1) if out_way > 0 else left - 2
        floors = [floor for floor in CAVE_FLOORS if 3 <= floor.width <= room]
        if not floors:
            continue
        exit_floor = floors[random.integers(len(floors))]
        leave = here.end(out_way)
        landing = _placed(here.row + CHUTE_UP, leave.column + out_way * 2, out_way, exit_floor)
        if not fits(landing, Step(JUMP, out_way, leave, landing.end(-out_way) if landing else leave, MEDIUM), here):
            continue
        far = landing.end(out_way)
        door = Platform(landing.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        if not fits(door, Step(DOOR, out_way, Block(landing.row, far.column - out_way), far), landing):
            continue
        break
    else:
        raise ValueError(f"{kind} seed {seed}: no chute fits ({why[0]})")
    # The walls, both sides of the shaft, from CHUTE_WALLS_FROM rows above the ground to the last ledge; the ground
    # beyond where he jumps in, as a dead end, to the right wall.
    scenery = []
    for screen in range(CHUTE_SCREENS):
        for wall_row in (3, 7, 11, 14):
            for column in WALL_COLUMNS:
                scenery.append(Platform(screen * ROWS + wall_row, column, WALLS[0]))
    last_ledge = platforms[-3].row
    taken = {cell for platform in platforms for cell in platform.cells()}
    for row in range(START_ROW + CHUTE_WALLS_FROM, last_ledge + 1):
        for column in (left - 1, right + 1):
            if (row, column) not in taken:
                scenery.append(Platform(row, column, wall))
                taken.add((row, column))
    ground_end = max(column for row, column in taken if row == START_ROW)
    plan = _cover(random, COLUMNS - 2 - ground_end, platforms[1].floor.block if len(platforms) > 1 else None)
    column = ground_end + 1
    for floor in plan or []:
        scenery.append(Platform(START_ROW, column, floor))
        column += floor.width
    return Level(kind, seed, CHUTE_SCREENS, tuple(platforms), tuple(steps), tuple(scenery))


# Up-through levels: layers 3 rows apart with a 1-3 block thin-floor gap requiring straight-up jumps. Layers of floor 3 rows apart, so each is a roof
# right over his head for the one below; each is solid across the level but for one stretch of thin floor, 1 to 3
# blocks wide, at a random place: the only way up. He walks along under the roof, left or right, until he is
# directly under it, and jumps straight up through it. On his map pink is the way and orange is not. Varied, not
# copied from stage 1 (D-032). Built directly rather than through _fitter: its rule of 5 clear rows over a jump is
# what keeps every other kind from ever asking for this; the prover is what shows each level can be climbed.
UP_THROUGH_KEY = 105        # mixed with the seed; never changed
UP_THROUGH_SCREENS = 2
UP_THROUGH_APART = 3        # rows between layers: the roof right over his head, and the most he climbs in a jump
UP_THROUGH_WALK = (2, 10)   # columns he walks under the roof to the way up
UP_THROUGH_SOLID = tuple(floor for floor in FLOORS if not floor.thin and floor.height == 1) + DIP_FLOORS
UP_THROUGH_THIN = tuple(floor for floor in FLOORS if floor.thin)


def _cover_with(random, room, last_block, choices):
    """Floors from `choices` that touch and cover exactly `room` columns, neighbours of different blocks; or None."""
    if room == 0:
        return []
    for floor in random.permutation(choices):
        if floor.width <= room and floor.block != last_block:
            rest = _cover_with(random, room - floor.width, floor.block, choices)
            if rest is not None:
                return [floor] + rest
    return None


def _make_up_through(kind, seed):
    random = np.random.default_rng([UP_THROUGH_KEY, seed])
    top = UP_THROUGH_SCREENS * ROWS
    rows = list(range(START_ROW, top - CEILING_ROWS + 1, UP_THROUGH_APART))
    platforms, steps, scenery = [], [], []
    standing = START_COLUMN          # the column he is on when a layer begins
    way_in = None                    # the thin stretch he came up through, as (first column, width)
    for number, row in enumerate(rows):
        last = number == len(rows) - 1
        # Where the way up from this layer is: a thin stretch in the next layer, 2 to 10 columns along, either way.
        if not last:
            for attempt in range(50):
                way = int(random.choice((-1, 1)))
                distance = int(random.integers(UP_THROUGH_WALK[0], UP_THROUGH_WALK[1] + 1))
                under = standing + way * distance            # the column he jumps from
                thin = UP_THROUGH_THIN[random.integers(len(UP_THROUGH_THIN))]
                first = under - int(random.integers(thin.width))
                if 1 <= first and first + thin.width - 1 <= COLUMNS - 2 and 1 <= under <= COLUMNS - 2:
                    break
            else:
                raise ValueError(f"{kind} seed {seed}: no room for the way up from row {row}")
        else:   # the door, 3 to 8 columns along
            for attempt in range(50):
                way = int(random.choice((-1, 1)))
                under = standing + way * int(random.integers(3, 9))
                if 1 <= under <= COLUMNS - 2 and 1 <= under - way <= COLUMNS - 2:
                    break
            else:
                raise ValueError(f"{kind} seed {seed}: no room for the door")
        # This layer's floor: the thin stretch he came up through (if any), then solid blocks to the far wall, laid
        # left to right; he stands on blocks of it from `standing` to `under`.
        layer, column = [], 1
        cells = {}
        if way_in is not None:
            cells.update({c: None for c in range(way_in[0], way_in[0] + way_in[1].width)})
        runs, run = [], []
        for c in range(1, COLUMNS - 1):
            if c in cells:
                if run:
                    runs.append(run)
                    run = []
            else:
                run.append(c)
        if run:
            runs.append(run)
        pieces = []
        if way_in is not None:
            pieces.append(Platform(row, way_in[0], way_in[1]))
        last_block = way_in[1].block if way_in is not None else None
        for run in runs:
            plan = _cover_with(random, len(run), last_block, UP_THROUGH_SOLID)
            if plan is None:
                raise ValueError(f"{kind} seed {seed}: row {row} cannot be filled")
            c = run[0]
            for floor in plan:
                pieces.append(Platform(row, c, floor))
                c += floor.width
                last_block = floor.block
        pieces.sort(key=lambda p: p.column)

        def piece_at(c):
            return next(p for p in pieces if p.column <= c < p.column + p.floor.width)
        # The way along: the pieces from where he stands to where he jumps (or to the door), in order.
        here = piece_at(standing)
        if number == 0:
            platforms.append(here)
        along = [here]
        c = standing
        while c != under:
            c += way
            p = piece_at(c)
            if p is not along[-1]:
                along.append(p)
        for before, after in zip(along, along[1:]):
            steps.append(Step(WALK, way, before.end(way), after.end(-way)))
            platforms.append(after)
        scenery += [p for p in pieces if p not in along]
        if last:   # the door on the far block of the last floor, at least 3 wide, as switchback's: touching the door's
            # side ends the stage, so it must be clear of the end of the walk onto that floor (log run 94)
            final = along[-1]
            if final.floor.width < 3:
                raise ValueError(f"{kind} seed {seed}: the last floor is too narrow for the door")
            far = final.end(way)
            door = Platform(row + EXIT_DOOR.height, far.column, EXIT_DOOR)
            steps.append(Step(DOOR, way, Block(row, far.column - way), far))
            platforms.append(door)
            break
        # Straight up through the thin stretch, onto it.
        target = Platform(rows[number + 1], first, thin)
        steps.append(Step(JUMP, way, Block(row, under), Block(rows[number + 1], under), SHORT))
        platforms.append(target)
        way_in = (first, thin)
        standing = under
    # Walls at both edges.
    for screen in range(UP_THROUGH_SCREENS):
        for wall_row in (3, 7, 11, 14):
            for column in WALL_COLUMNS:
                scenery.append(Platform(screen * ROWS + wall_row, column, WALLS[0]))
    return Level(kind, seed, UP_THROUGH_SCREENS, tuple(platforms), tuple(steps), tuple(scenery))


# Composite multi-mechanic levels: 2-screen climbs blending open thin-floor vertical chains,
# open-air mixed/wrap jumps, low-roof cave passages, and mini walled shafts in a single climb.
COMPOSITE_KEY = 106
COMPOSITE_SCREENS = 2
COMPOSITE_SOLID = tuple(floor for floor in FLOORS if not floor.thin and floor.height == 1)
COMPOSITE_THIN = tuple(floor for floor in FLOORS if floor.thin and floor.height == 1)
COMPOSITE_THIN_WIDE = tuple(floor for floor in COMPOSITE_THIN if floor.width >= 2)
COMPOSITE_SOLID_WIDE = tuple(floor for floor in COMPOSITE_SOLID if floor.width >= 3)
COMPOSITE_SOLID_1 = tuple(floor for floor in COMPOSITE_SOLID if floor.width == 1)


def _make_composite(kind, seed):
    random = np.random.default_rng([COMPOSITE_KEY, seed])
    top = COMPOSITE_SCREENS * ROWS
    max_row = top - CEILING_ROWS

    for attempt in range(40):
        platforms, steps, scenery = [], [], []
        first_floor = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
        first_col = max(0, min(COLUMNS - first_floor.width, START_COLUMN - int(random.integers(min(first_floor.width, START_COLUMN + 1)))))
        here = Platform(START_ROW, first_col, first_floor)
        platforms.append(here)
        way = int(random.choice((-1, 1)))
        last_seg = None
        ok = True

        def add_jump(src, target_row, target_col, floor, jump_way, allow_straight=False):
            if target_row > max_row or target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(target_row, target_col, floor)
            if allow_straight:
                overlap = sorted(set(range(src.column, src.column + src.floor.width))
                                 & set(range(new.column, new.column + new.floor.width)))
                if overlap:
                    col = overlap[int(random.integers(len(overlap)))]
                    steps.append(Step(JUMP, jump_way, Block(src.row, col), Block(new.row, col), SHORT))
                    platforms.append(new)
                    return new
            leave = src.end(jump_way)
            land = new.end(-jump_way)
            dist = ((land.column - leave.column) * jump_way) % COLUMNS
            up = new.row - src.row
            if up not in REACH:
                return None
            max_reach = REACH[up][1 if jump_way < 0 else 2]
            if src.floor.width == 1:
                max_reach = min(max_reach, 3)
            if not (1 <= dist <= max_reach):
                return None
            size = SHORT if dist <= 2 else (MEDIUM if dist <= 4 else LONG)
            steps.append(Step(JUMP, jump_way, leave, land, size))
            platforms.append(new)
            return new

        for _ in range(4):
            if here.row >= max_row - 5:
                break
            choices = ["thin_chain", "thin_chain", "open_jumps", "cave_band", "mini_shaft"]
            if last_seg in choices:
                choices = [c for c in choices if c != last_seg]
            seg = choices[int(random.integers(len(choices)))]
            last_seg = seg

            if seg == "thin_chain":
                # Open-air thin-floor vertical chain (straight-up through-jumps + lateral/wrap hops, no side walls).
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = int(random.choice((2, 3, 3)))
                    pool_t = COMPOSITE_THIN_WIDE if random.random() < 0.75 else COMPOSITE_THIN
                    floor = pool_t[random.integers(len(pool_t))]
                    if random.random() < 0.45:
                        src_cols = list(range(here.column, here.column + here.floor.width))
                        anchor = src_cols[int(random.integers(len(src_cols)))]
                        col = max(0, min(COLUMNS - floor.width, anchor - int(random.integers(floor.width))))
                        nxt = add_jump(here, here.row + up, col, floor, way, allow_straight=True)
                    else:
                        if random.random() < 0.5:
                            way = -way
                        max_d = min(4, REACH[up][1 if way < 0 else 2])
                        if here.floor.width == 1:
                            max_d = min(max_d, 3)
                        dist = int(random.integers(2, max(3, max_d + 1)))
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                        if col < 0 or col + floor.width > COLUMNS:
                            way = -way
                            leave = here.end(way)
                            land_col = (leave.column + way * dist) % COLUMNS
                            col = land_col if way > 0 else land_col - floor.width + 1
                        nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "open_jumps":
                # Open-air mixed solid & thin jumps with screen wrap.
                n_steps = int(random.integers(2, 4))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    if random.random() < 0.35:
                        way = -way
                    up = int(random.choice((2, 2, 3)))
                    pool_f = COMPOSITE_THIN_WIDE if random.random() < 0.45 else COMPOSITE_SOLID_WIDE
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 3)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        continue
                    here = nxt

            elif seg == "cave_band":
                # Low-roof horizontal walk followed by straight-up breakout through a thin floor.
                if here.row + 6 > max_row - 3:
                    continue
                up = int(random.choice((2, 3)))
                f4 = [f for f in COMPOSITE_SOLID if f.width == 4]
                if not f4:
                    continue
                land_f = f4[random.integers(len(f4))]
                walk_f = f4[random.integers(len(f4))]
                leave = here.end(way)
                if way > 0 and leave.column + 2 + 8 > COLUMNS:
                    way = -1
                    leave = here.end(way)
                elif way < 0 and leave.column - 2 - 7 < 0:
                    way = 1
                    leave = here.end(way)
                dist = 2
                land_col = leave.column + way * dist
                col1 = land_col if way > 0 else land_col - 3
                col2 = col1 + 4 if way > 0 else col1 - 4
                if not (0 <= col1 and col1 + 4 <= COLUMNS and 0 <= col2 and col2 + 4 <= COLUMNS):
                    continue
                p1 = add_jump(here, here.row + up, col1, land_f, way)
                if p1 is None:
                    continue
                p2 = Platform(p1.row, col2, walk_f)
                steps.append(Step(WALK, way, p1.end(way), p2.end(-way)))
                platforms.append(p2)
                roof_row = p2.row + 3
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                far_col = p2.end(way).column
                for c in range(p2.column, p2.column + 4):
                    if c != far_col:
                        scenery.append(Platform(roof_row, c, wall_b))
                thin_2 = [f for f in COMPOSITE_THIN if f.width == 2]
                exit_thin = thin_2[random.integers(len(thin_2))]
                tcol = far_col if (far_col + 2 <= COLUMNS and way > 0) else max(0, far_col - 1)
                p3 = add_jump(p2, roof_row, tcol, exit_thin, way, allow_straight=True)
                if p3 is None:
                    ok = False
                    break
                here = p3

            elif seg == "mini_shaft":
                # Compact 2-ledge walled shaft (2 blocks wide) in mid-air, exiting over the top wall.
                if here.row + 12 > max_row - 3:
                    continue
                shaft_left = int(random.integers(5, COLUMNS - 7))
                shaft_right = shaft_left + 1
                if here.column + here.floor.width // 2 <= shaft_left:
                    entry_way = 1
                    first_side = -1
                    land_c = shaft_left - 2
                else:
                    entry_way = -1
                    first_side = 1
                    land_c = shaft_right + 1
                f2_thin = [f for f in COMPOSITE_THIN if f.width == 2]
                leave = here.end(entry_way)
                dist = ((land_c - leave.column) * entry_way) % COLUMNS
                if not (1 <= dist <= min(3, REACH[2][1 if entry_way < 0 else 2])):
                    continue
                p_entry = add_jump(here, here.row + 2, land_c, f2_thin[random.integers(len(f2_thin))], entry_way)
                if p_entry is None:
                    continue
                cur = p_entry
                side = first_side
                jway = entry_way
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                thin_1 = [f for f in COMPOSITE_THIN if f.width == 1]
                shaft_ok = True
                for _ in range(2):
                    lcol = shaft_left if side < 0 else shaft_right
                    ledge = add_jump(cur, cur.row + 3, lcol, thin_1[random.integers(len(thin_1))], jway)
                    if ledge is None:
                        shaft_ok = False
                        break
                    cur = ledge
                    side = -side
                    jway = side
                if not shaft_ok:
                    ok = False
                    break
                for r in range(p_entry.row + 4, cur.row + 1):
                    scenery.append(Platform(r, shaft_left - 1, wall_b))
                    scenery.append(Platform(r, shaft_right + 1, wall_b))
                out_way = -side
                out_land = (shaft_left - 2) if out_way < 0 else (shaft_right + 2)
                f4 = [f for f in COMPOSITE_SOLID if f.width == 4]
                exit_f = f4[random.integers(len(f4))]
                ecol = out_land if out_way > 0 else out_land - 3
                p_exit = add_jump(cur, cur.row + 2, ecol, exit_f, out_way)
                if p_exit is None:
                    ok = False
                    break
                here = p_exit
                way = out_way

        if not ok or len(platforms) < 5:
            continue

        if here.floor.width < 3 or here.floor.thin:
            exit_f = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
            leave = here.end(way)
            land_col = (leave.column + way * 2) % COLUMNS
            col = land_col if way > 0 else land_col - exit_f.width + 1
            if col < 0 or col + exit_f.width > COLUMNS:
                way = -way
                leave = here.end(way)
                land_col = (leave.column + way * 2) % COLUMNS
                col = land_col if way > 0 else land_col - exit_f.width + 1
            final = add_jump(here, min(max_row, here.row + 2), col, exit_f, way)
            if final is None:
                continue
            here = final

        far = here.end(way)
        door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        steps.append(Step(DOOR, way, Block(here.row, far.column - way), far))
        platforms.append(door)
        return Level(kind, seed, COMPOSITE_SCREENS, tuple(platforms), tuple(steps), tuple(scenery))

    raise ValueError(f"{kind} seed {seed}: no composite level fit")


# Upper-stage multi-mechanic levels: 3-screen climbs with narrower ledges (1-2 blocks),
# tighter screen-wrap jumps, and steeper vertical thin-floor chains.
UPPER_KEY = 107
UPPER_SCREENS = 3
ENDURANCE_KEY = 109
ENDURANCE_SCREENS = 4
GAUNTLET_KEY = 113
GAUNTLET_SCREENS = 4
STEPS_KEY = 117
STEPS_SCREENS = 3
ALCOVE_KEY = 123
ALCOVE_SCREENS = 3
MARATHON_KEY = 127
PILLARS_KEY = 131
BREAKOUT_KEY = 137
UPPER_NARROW_THIN = tuple(floor for floor in COMPOSITE_THIN if floor.width <= 2)
UPPER_NARROW_SOLID = tuple(floor for floor in COMPOSITE_SOLID if floor.width <= 3)


def _make_upper(kind, seed, screens=UPPER_SCREENS, key=UPPER_KEY, min_row=26, min_platforms=8, max_segments=7,
                include_cave_band=False, include_step_ups=False, include_alcoves=False):
    random = np.random.default_rng([key, seed])
    top = screens * ROWS
    max_row = top - CEILING_ROWS

    for _attempt in range(50):
        platforms, steps, scenery = [], [], []
        first_floor = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
        first_col = max(0, min(COLUMNS - first_floor.width, START_COLUMN - int(random.integers(min(first_floor.width, START_COLUMN + 1)))))
        here = Platform(START_ROW, first_col, first_floor)
        platforms.append(here)
        way = int(random.choice((-1, 1)))
        last_seg = None
        ok = True

        def add_jump(src, target_row, target_col, floor, jump_way, allow_straight=False):
            if target_row > max_row or target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(target_row, target_col, floor)
            if any(_near(new, old) for old in platforms if old is not src):
                return None
            if allow_straight:
                overlap = sorted(set(range(src.column, src.column + src.floor.width))
                                 & set(range(new.column, new.column + new.floor.width)))
                if overlap:
                    col = overlap[int(random.integers(len(overlap)))]
                    steps.append(Step(JUMP, jump_way, Block(src.row, col), Block(new.row, col), SHORT))
                    platforms.append(new)
                    return new
            leave = src.end(jump_way)
            land = new.end(-jump_way)
            dist = ((land.column - leave.column) * jump_way) % COLUMNS
            up = new.row - src.row
            if up not in REACH:
                return None
            max_reach = REACH[up][1 if jump_way < 0 else 2]
            if src.floor.width == 1:
                max_reach = min(max_reach, 3)
            if not (1 <= dist <= max_reach):
                return None
            size = SHORT if dist <= 2 else (MEDIUM if dist <= 4 else LONG)
            step = Step(JUMP, jump_way, leave, land, size)
            corridor = _corridor(step, (src, new))
            if any(_inside(old, corridor) for old in platforms if old is not src):
                return None
            steps.append(step)
            platforms.append(new)
            return new

        for _ in range(max_segments):
            if here.row >= max_row - 5:
                break
            choices = ["narrow_thin_chain", "narrow_thin_chain", "wrap_jumps", "staggered_ledges", "mini_shaft"]
            if include_alcoves:
                choices = ["dead_end_detour", "dead_end_detour", "walled_thin", "walled_thin", "step_ups", "cave_band", "narrow_thin_chain", "wrap_jumps"]
            elif include_step_ups:
                choices = ["step_ups", "step_ups", "step_ups", "cave_band", "narrow_thin_chain", "wrap_jumps", "staggered_ledges"]
            elif include_cave_band:
                choices = ["cave_band", "cave_band", "narrow_thin_chain", "wrap_jumps", "staggered_ledges", "mini_shaft"]
            if last_seg in choices:
                choices = [c for c in choices if c != last_seg]
            seg = choices[int(random.integers(len(choices)))]
            last_seg = seg

            if seg == "dead_end_detour":
                # Place a decoy dead-end pocket (solid ledge + blocking wall/overhang) on one side while
                # routing the real proven path cleanly around the opposite side, training dead-end escape & backtracking.
                if here.row + 7 > max_row - 3:
                    continue
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                # Build real upward exit on `way` side first (2-3 steps).
                route_way = way if random.random() < 0.5 else -way
                f3 = tuple(f for f in COMPOSITE_SOLID if f.width in (3, 4))
                floor1 = f3[random.integers(len(f3))]
                leave = here.end(route_way)
                dist = int(random.choice((2, 3)))
                land_col = (leave.column + route_way * dist) % COLUMNS
                col1 = land_col if route_way > 0 else land_col - floor1.width + 1
                if not (0 <= col1 and col1 + floor1.width <= COLUMNS):
                    route_way = -route_way
                    leave = here.end(route_way)
                    land_col = (leave.column + route_way * dist) % COLUMNS
                    col1 = land_col if route_way > 0 else land_col - floor1.width + 1
                p1 = add_jump(here, here.row + 2, col1, floor1, route_way)
                if p1 is None:
                    continue
                # Place a tempting dead-end ledge on the opposite side of `here` capped by a low solid roof & wall.
                decoy_way = -route_way
                decoy_start = here.end(decoy_way).column + decoy_way * 2
                d_cols = [decoy_start + decoy_way * k for k in range(3)]
                if all(1 <= c < COLUMNS - 1 for c in d_cols):
                    d_row = here.row + 2
                    blocked = set()
                    for p in platforms:
                        for pr, pc in p.cells():
                            for dr in (-1, 0, 1):
                                for dc in (-1, 0, 1):
                                    blocked.add((pr + dr, pc + dc))
                    decoy_cells = [(d_row, c) for c in d_cols]
                    roof_cells = [(d_row + 3, c) for c in d_cols]
                    wall_col = d_cols[-1] + decoy_way
                    wall_cells = [(d_row + dr, wall_col) for dr in range(0, 4)] if 0 <= wall_col < COLUMNS else []
                    all_decoy = decoy_cells + roof_cells + wall_cells
                    if not any(cell in blocked for cell in all_decoy):
                        for r_c, c_c in all_decoy:
                            scenery.append(Platform(r_c, c_c, wall_b))
                here, way = p1, route_way

            elif seg == "walled_thin":
                # Thin floor tucked directly next to a 3-block vertical solid wall pillar (like ==#),
                # training clean vertical alignment under thin ledges without bonking adjacent walls.
                if here.row + 6 > max_row - 3:
                    continue
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                thin_2 = tuple(f for f in COMPOSITE_THIN if f.width == 2)
                floor_t = thin_2[random.integers(len(thin_2))]
                up = int(random.choice((2, 3)))
                dist = int(random.choice((2, 3)))
                leave = here.end(way)
                land_col = (leave.column + way * dist) % COLUMNS
                col = land_col if way > 0 else land_col - floor_t.width + 1
                if not (1 <= col and col + floor_t.width <= COLUMNS - 1):
                    way = -way
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor_t.width + 1
                if not (1 <= col and col + floor_t.width <= COLUMNS - 1):
                    continue
                p_thin = add_jump(here, here.row + up, col, floor_t, way)
                if p_thin is None:
                    continue
                # Add a 3-block vertical pillar on the far side of the thin floor (clear of the jump corridor).
                pillar_col = p_thin.column + p_thin.floor.width if way > 0 else p_thin.column - 1
                if 0 <= pillar_col < COLUMNS:
                    occupied = {cell for p in platforms for cell in p.cells()}
                    pillar_cells = [(p_thin.row + dr, pillar_col) for dr in (0, 1, 2) if p_thin.row + dr <= max_row]
                    if pillar_cells and not any(cell in occupied for cell in pillar_cells):
                        for r_c, c_c in pillar_cells:
                            scenery.append(Platform(r_c, c_c, wall_b))
                here = p_thin

            elif seg == "step_ups":
                # Stepped solid terrain: adjacent 1-block and 2-block step-ups (dist=1, up=1..2)
                # including thin-floor-to-adjacent-solid-step transitions and optional overhead roofs.
                n_steps = int(random.integers(3, 6))
                step_way = way if random.random() < 0.7 else -way
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                for _ in range(n_steps):
                    if here.row + 4 > max_row - 3:
                        break
                    up = int(random.choice((1, 1, 1, 2)))
                    dist = 1 if (up == 1 and random.random() < 0.85) else int(random.choice((1, 2)))
                    pool_f = tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3, 4))
                    if random.random() < 0.25:
                        pool_f = tuple(f for f in COMPOSITE_THIN if f.width == 2)
                    floor = pool_f[random.integers(len(pool_f))]
                    leave = here.end(step_way)
                    land_col = (leave.column + step_way * dist) % COLUMNS
                    col = land_col if step_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        step_way = -step_way
                        leave = here.end(step_way)
                        land_col = (leave.column + step_way * dist) % COLUMNS
                        col = land_col if step_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        break
                    nxt = Platform(here.row + up, col, floor)
                    # Check clearance against older platforms (allow direct adjacency to `here`).
                    if any(_near(nxt, old) for old in platforms if old is not here):
                        break
                    size = SHORT if dist <= 2 else MEDIUM
                    step = Step(JUMP, step_way, leave, nxt.end(-step_way), size)
                    corridor = _corridor(step, (here, nxt))
                    if any(_inside(old, corridor) for old in platforms if old is not here):
                        break
                    steps.append(step)
                    platforms.append(nxt)
                    # Optionally add a 1-block solid backing underneath step-up to look like solid stepped terrain.
                    if not floor.thin and dist == 1 and up == 1 and nxt.row - 1 > START_ROW:
                        for c_fill in range(nxt.column, nxt.column + floor.width):
                            if not any((nxt.row - 1, c_fill) in p.cells() for p in platforms):
                                scenery.append(Platform(nxt.row - 1, c_fill, wall_b))
                    here = nxt
                way = step_way

            elif seg == "cave_band":
                # Low-roof horizontal walk followed by straight-up breakout through a thin floor.
                if here.row + 6 > max_row - 3:
                    continue
                up = int(random.choice((2, 3)))
                f4 = [f for f in COMPOSITE_SOLID if f.width == 4]
                if not f4:
                    continue
                land_f = f4[random.integers(len(f4))]
                walk_f = f4[random.integers(len(f4))]
                leave = here.end(way)
                if way > 0 and leave.column + 2 + 8 > COLUMNS:
                    way = -1
                    leave = here.end(way)
                elif way < 0 and leave.column - 2 - 7 < 0:
                    way = 1
                    leave = here.end(way)
                dist = 2
                land_col = leave.column + way * dist
                col1 = land_col if way > 0 else land_col - 3
                col2 = col1 + 4 if way > 0 else col1 - 4
                if not (0 <= col1 and col1 + 4 <= COLUMNS and 0 <= col2 and col2 + 4 <= COLUMNS):
                    continue
                p1 = add_jump(here, here.row + up, col1, land_f, way)
                if p1 is None:
                    continue
                p2 = Platform(p1.row, col2, walk_f)
                steps.append(Step(WALK, way, p1.end(way), p2.end(-way)))
                platforms.append(p2)
                roof_row = p2.row + 3
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                far_col = p2.end(way).column
                for c in range(p2.column, p2.column + 4):
                    if c != far_col:
                        scenery.append(Platform(roof_row, c, wall_b))
                thin_2 = [f for f in COMPOSITE_THIN if f.width == 2]
                exit_thin = thin_2[random.integers(len(thin_2))]
                tcol = far_col if (far_col + 2 <= COLUMNS and way > 0) else max(0, far_col - 1)
                p3 = add_jump(p2, roof_row, tcol, exit_thin, way, allow_straight=True)
                if p3 is None:
                    ok = False
                    break
                here = p3

            elif seg == "narrow_thin_chain":
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3, 3)))
                    thin_2 = tuple(f for f in UPPER_NARROW_THIN if f.width == 2)
                    floor = thin_2[random.integers(len(thin_2))] if (thin_2 and random.random() < 0.7) else UPPER_NARROW_THIN[random.integers(len(UPPER_NARROW_THIN))]
                    if here.floor.width >= 2 and floor.width >= 2 and random.random() < 0.35:
                        src_cols = list(range(here.column, here.column + here.floor.width))
                        anchor = src_cols[int(random.integers(len(src_cols)))]
                        col = max(0, min(COLUMNS - floor.width, anchor - int(random.integers(floor.width))))
                        nxt = add_jump(here, here.row + up, col, floor, way, allow_straight=True)
                    else:
                        if random.random() < 0.55:
                            way = -way
                        max_d = min(4, REACH[up][1 if way < 0 else 2])
                        if here.floor.width == 1:
                            max_d = min(max_d, 2)
                        dist = int(random.integers(2, max(3, max_d + 1)))
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                        if col < 0 or col + floor.width > COLUMNS:
                            way = -way
                            leave = here.end(way)
                            land_col = (leave.column + way * dist) % COLUMNS
                            col = land_col if way > 0 else land_col - floor.width + 1
                        nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "wrap_jumps":
                # Drive toward the nearest screen edge and execute a wrap jump across the boundary.
                n_steps = int(random.integers(3, 5))
                wrap_way = -1 if here.column < COLUMNS // 2 else 1
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 2, 3)))
                    pool_f = tuple(f for f in COMPOSITE_THIN if f.width == 2) if random.random() < 0.5 else tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3, 4))
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if wrap_way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 2)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(wrap_way)
                    land_col = (leave.column + wrap_way * dist) % COLUMNS
                    col = land_col if wrap_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        continue
                    nxt = add_jump(here, here.row + up, col, floor, wrap_way)
                    if nxt is None:
                        continue
                    here = nxt
                way = wrap_way

            elif seg == "staggered_ledges":
                # Alternating narrow 2-3 block ledges with frequent direction reversals.
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    way = -way if random.random() < 0.65 else way
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3)))
                    pool_f = tuple(f for f in UPPER_NARROW_THIN if f.width == 2) if random.random() < 0.5 else tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3))
                    if not pool_f:
                        pool_f = UPPER_NARROW_SOLID
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 2)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        way = -way
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "mini_shaft":
                if here.row + 12 > max_row - 3:
                    continue
                shaft_left = int(random.integers(5, COLUMNS - 7))
                shaft_right = shaft_left + 1
                if here.column + here.floor.width // 2 <= shaft_left:
                    entry_way, first_side, land_c = 1, -1, shaft_left - 2
                else:
                    entry_way, first_side, land_c = -1, 1, shaft_right + 1
                f2_thin = [f for f in COMPOSITE_THIN if f.width == 2]
                leave = here.end(entry_way)
                dist = ((land_c - leave.column) * entry_way) % COLUMNS
                if not (1 <= dist <= min(3, REACH[2][1 if entry_way < 0 else 2])):
                    continue
                p_entry = add_jump(here, here.row + 2, land_c, f2_thin[random.integers(len(f2_thin))], entry_way)
                if p_entry is None:
                    continue
                cur, side, jway = p_entry, first_side, entry_way
                wall_b = COMPOSITE_SOLID_1[random.integers(len(COMPOSITE_SOLID_1))]
                thin_1 = [f for f in COMPOSITE_THIN if f.width == 1]
                shaft_ok = True
                for _ in range(2):
                    lcol = shaft_left if side < 0 else shaft_right
                    ledge = add_jump(cur, cur.row + 3, lcol, thin_1[random.integers(len(thin_1))], jway)
                    if ledge is None:
                        shaft_ok = False
                        break
                    cur, side, jway = ledge, -side, -side
                if not shaft_ok:
                    ok = False
                    break
                for r in range(p_entry.row + 4, cur.row + 1):
                    scenery.append(Platform(r, shaft_left - 1, wall_b))
                    scenery.append(Platform(r, shaft_right + 1, wall_b))
                out_way = -side
                out_land = (shaft_left - 2) if out_way < 0 else (shaft_right + 2)
                f4 = [f for f in COMPOSITE_SOLID if f.width == 4]
                exit_f = f4[random.integers(len(f4))]
                ecol = out_land if out_way > 0 else out_land - 3
                p_exit = add_jump(cur, cur.row + 2, ecol, exit_f, out_way)
                if p_exit is None:
                    ok = False
                    break
                here, way = p_exit, out_way

        if not ok or len(platforms) < min_platforms or here.row < min_row:
            continue

        if here.floor.width < 3 or here.floor.thin:
            exit_f = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
            leave = here.end(way)
            land_col = (leave.column + way * 2) % COLUMNS
            col = land_col if way > 0 else land_col - exit_f.width + 1
            if col < 0 or col + exit_f.width > COLUMNS:
                way = -way
                leave = here.end(way)
                land_col = (leave.column + way * 2) % COLUMNS
                col = land_col if way > 0 else land_col - exit_f.width + 1
            final = add_jump(here, min(max_row, here.row + 2), col, exit_f, way)
            if final is None:
                continue
            here = final

        far = here.end(way)
        door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        steps.append(Step(DOOR, way, Block(here.row, far.column - way), far))
        platforms.append(door)
        return Level(kind, seed, screens, tuple(platforms), tuple(steps), tuple(scenery))

    raise ValueError(f"{kind} seed {seed}: no {kind} level fit")


def _make_marathon(kind, seed):
    """5-6 screen marathon climbs blending solid-floor corridors, open-air climbs, wrap jumps, and narrow upper ledges."""
    random = np.random.default_rng([MARATHON_KEY, seed])
    screens = int(random.choice((5, 6)))
    top = screens * ROWS
    max_row = top - CEILING_ROWS
    min_row = (screens - 1) * ROWS + 1
    min_platforms = 16 if screens == 5 else 20
    max_segments = 16 if screens == 5 else 20

    for _attempt in range(60):
        platforms, steps, scenery = [], [], []
        first_floor = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
        first_col = max(0, min(COLUMNS - first_floor.width, START_COLUMN - int(random.integers(min(first_floor.width, START_COLUMN + 1)))))
        here = Platform(START_ROW, first_col, first_floor)
        platforms.append(here)
        way = int(random.choice((-1, 1)))
        last_seg = None
        ok = True

        def add_jump(src, target_row, target_col, floor, jump_way, allow_straight=False):
            if target_row > max_row or target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(target_row, target_col, floor)
            if any(_near(new, old) for old in platforms if old is not src):
                return None
            if allow_straight:
                overlap = sorted(set(range(src.column, src.column + src.floor.width))
                                 & set(range(new.column, new.column + new.floor.width)))
                if len(overlap) >= 2:
                    col = overlap[int(random.integers(len(overlap)))]
                    steps.append(Step(JUMP, jump_way, Block(src.row, col), Block(new.row, col), SHORT))
                    platforms.append(new)
                    return new
            leave = src.end(jump_way)
            land = new.end(-jump_way)
            dist = ((land.column - leave.column) * jump_way) % COLUMNS
            up = new.row - src.row
            if up not in REACH:
                return None
            max_reach = REACH[up][1 if jump_way < 0 else 2]
            if src.floor.width == 1:
                max_reach = min(max_reach, 2)
            elif src.floor.width == 2:
                max_reach = min(max_reach, 3 if up <= 2 else 2)
            if not (1 <= dist <= max_reach):
                return None
            size = SHORT if dist <= 2 else (MEDIUM if dist <= 4 else LONG)
            step = Step(JUMP, jump_way, leave, land, size)
            corridor = _corridor(step, (src, new))
            if any(_inside(old, corridor) for old in platforms if old is not src):
                return None
            steps.append(step)
            platforms.append(new)
            return new

        for _ in range(max_segments):
            if here.row >= max_row - 5:
                break
            upper_half = here.row >= int(max_row * 0.45)
            if upper_half:
                choices = ["narrow_thin_chain", "narrow_thin_chain", "staggered_ledges", "wrap_jumps", "open_air_climb", "solid_corridor"]
            else:
                choices = ["solid_corridor", "solid_corridor", "open_air_climb", "open_air_climb", "wrap_jumps", "staggered_ledges"]
            if last_seg in choices:
                choices = [c for c in choices if c != last_seg]
            seg = choices[int(random.integers(len(choices)))]
            last_seg = seg

            if seg == "solid_corridor":
                # Wide solid-brick corridor (2 adjacent 4-block solid floors with optional step-up / roof),
                # modeling sustained horizontal Snake/Reaper corridors before climbing up.
                if here.row + 5 > max_row - 3:
                    continue
                up = int(random.choice((2, 3)))
                f4 = [f for f in COMPOSITE_SOLID if f.width == 4]
                if not f4:
                    continue
                corr_way = way
                leave = here.end(corr_way)
                if corr_way > 0 and leave.column + 2 + 8 > COLUMNS:
                    corr_way = -1
                    leave = here.end(corr_way)
                elif corr_way < 0 and leave.column - 2 - 7 < 0:
                    corr_way = 1
                    leave = here.end(corr_way)
                dist = 2
                land_col = leave.column + corr_way * dist
                col1 = land_col if corr_way > 0 else land_col - 3
                col2 = col1 + 4 if corr_way > 0 else col1 - 4
                if not (0 <= col1 and col1 + 4 <= COLUMNS and 0 <= col2 and col2 + 4 <= COLUMNS):
                    continue
                p1 = add_jump(here, here.row + up, col1, f4[random.integers(len(f4))], corr_way)
                if p1 is None:
                    continue
                p2 = Platform(p1.row, col2, f4[random.integers(len(f4))])
                if any(_near(p2, old) for old in platforms if old is not p1):
                    here, way = p1, corr_way
                    continue
                steps.append(Step(WALK, corr_way, p1.end(corr_way), p2.end(-corr_way)))
                platforms.append(p2)
                here, way = p2, corr_way

            elif seg == "open_air_climb":
                # Open-air medium/long jumps across mixed thin and solid 2-4 block ledges (Flier arena).
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    if random.random() < 0.45:
                        way = -way
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3, 3)))
                    pool_f = COMPOSITE_THIN if random.random() < 0.55 else tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3, 4))
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 2)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        way = -way
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "wrap_jumps":
                # Drive across the horizontal screen boundary with wrap jumps.
                n_steps = int(random.integers(3, 5))
                wrap_way = -1 if here.column < COLUMNS // 2 else 1
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 2, 3)))
                    pool_f = tuple(f for f in COMPOSITE_THIN if f.width == 2) if random.random() < 0.5 else tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3, 4))
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if wrap_way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 2)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(wrap_way)
                    land_col = (leave.column + wrap_way * dist) % COLUMNS
                    col = land_col if wrap_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        continue
                    nxt = add_jump(here, here.row + up, col, floor, wrap_way)
                    if nxt is None:
                        continue
                    here = nxt
                way = wrap_way

            elif seg == "narrow_thin_chain":
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3, 3)))
                    thin_2 = tuple(f for f in UPPER_NARROW_THIN if f.width == 2)
                    floor = thin_2[random.integers(len(thin_2))] if (thin_2 and random.random() < 0.7) else UPPER_NARROW_THIN[random.integers(len(UPPER_NARROW_THIN))]
                    if here.floor.width >= 2 and floor.width >= 2 and random.random() < 0.35:
                        src_cols = list(range(here.column, here.column + here.floor.width))
                        anchor = src_cols[int(random.integers(len(src_cols)))]
                        col = max(0, min(COLUMNS - floor.width, anchor - int(random.integers(floor.width))))
                        nxt = add_jump(here, here.row + up, col, floor, way, allow_straight=True)
                    else:
                        if random.random() < 0.55:
                            way = -way
                        max_d = min(4, REACH[up][1 if way < 0 else 2])
                        if here.floor.width == 1:
                            max_d = min(max_d, 2)
                        dist = int(random.integers(2, max(3, max_d + 1)))
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                        if col < 0 or col + floor.width > COLUMNS:
                            way = -way
                            leave = here.end(way)
                            land_col = (leave.column + way * dist) % COLUMNS
                            col = land_col if way > 0 else land_col - floor.width + 1
                        nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "staggered_ledges":
                n_steps = int(random.integers(3, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    way = -way if random.random() < 0.65 else way
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3)))
                    pool_f = tuple(f for f in UPPER_NARROW_THIN if f.width == 2) if random.random() < 0.5 else tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3))
                    if not pool_f:
                        pool_f = UPPER_NARROW_SOLID
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = min(4, REACH[up][1 if way < 0 else 2])
                    if here.floor.width == 1:
                        max_d = min(max_d, 2)
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        way = -way
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

        if not ok or len(platforms) < min_platforms or here.row < min_row:
            continue

        if here.floor.width < 3 or here.floor.thin:
            exit_f = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
            leave = here.end(way)
            land_col = (leave.column + way * 2) % COLUMNS
            col = land_col if way > 0 else land_col - exit_f.width + 1
            if col < 0 or col + exit_f.width > COLUMNS:
                way = -way
                leave = here.end(way)
                land_col = (leave.column + way * 2) % COLUMNS
                col = land_col if way > 0 else land_col - exit_f.width + 1
            final = add_jump(here, min(max_row, here.row + 2), col, exit_f, way)
            if final is None:
                continue
            here = final

        far = here.end(way)
        door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        steps.append(Step(DOOR, way, Block(here.row, far.column - way), far))
        platforms.append(door)
        return Level(kind, seed, screens, tuple(platforms), tuple(steps), tuple(scenery))

    raise ValueError(f"{kind} seed {seed}: no {kind} level fit")


def _make_pillars(kind, seed):
    """3-4 screen precision climbs blending 1-block solid/thin stepping stones, vertical pillars,
    walled overhang breakouts (wall-backed 1-2 block ledges under low roofs), and wrap jumps."""
    random = np.random.default_rng([PILLARS_KEY, seed])
    screens = int(random.choice((3, 4)))
    top = screens * ROWS
    max_row = top - CEILING_ROWS
    min_row = (screens - 1) * ROWS + 1
    min_platforms = 11 if screens == 3 else 14
    max_segments = 10 if screens == 3 else 13
    thin_1 = tuple(f for f in COMPOSITE_THIN if f.width == 1)
    thin_2 = tuple(f for f in COMPOSITE_THIN if f.width == 2)
    solid_1 = COMPOSITE_SOLID_1
    solid_23 = tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3))
    solid_4 = tuple(f for f in COMPOSITE_SOLID if f.width == 4)

    for _attempt in range(60):
        platforms, steps, scenery = [], [], []
        first_floor = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
        first_col = max(0, min(COLUMNS - first_floor.width, START_COLUMN - int(random.integers(min(first_floor.width, START_COLUMN + 1)))))
        here = Platform(START_ROW, first_col, first_floor)
        platforms.append(here)
        way = int(random.choice((-1, 1)))
        last_seg = None
        ok = True

        def add_jump(src, target_row, target_col, floor, jump_way):
            if target_row > max_row or target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(target_row, target_col, floor)
            if any(_near(new, old) for old in platforms if old is not src):
                return None
            leave = src.end(jump_way)
            land = new.end(-jump_way)
            dist = ((land.column - leave.column) * jump_way) % COLUMNS
            up = new.row - src.row
            if up not in REACH:
                return None
            max_reach = REACH[up][1 if jump_way < 0 else 2]
            if src.floor.width == 1:
                max_reach = min(max_reach, 3 if up <= 2 else 2)
            elif src.floor.width == 2:
                max_reach = min(max_reach, 3 if up <= 2 else 2)
            if not (1 <= dist <= max_reach):
                return None
            size = SHORT if dist <= 2 else (MEDIUM if dist <= 4 else LONG)
            step = Step(JUMP, jump_way, leave, land, size)
            corridor = _corridor(step, (src, new))
            if any(_inside(old, corridor) for old in platforms if old is not src):
                return None
            steps.append(step)
            platforms.append(new)
            return new

        for seg_idx in range(max_segments):
            if here.row >= max_row - 5:
                break
            if seg_idx == 0:
                choices = ["overhang_ledge", "pillar_stones"]
            else:
                choices = ["pillar_stones", "pillar_stones", "overhang_ledge", "overhang_ledge", "wrap_jumps", "narrow_thin"]
            if last_seg in choices and len(set(choices)) > 1:
                choices = [c for c in choices if c != last_seg]
            seg = choices[int(random.integers(len(choices)))]
            last_seg = seg

            if seg == "pillar_stones":
                # Chain of 1-block solid stepping stones (with optional vertical pillars underneath)
                # and 1-block thin stepping stones spaced 2-3 blocks apart.
                n_steps = int(random.integers(3, 6))
                wall_b = solid_1[random.integers(len(solid_1))]
                stone_way = way if random.random() < 0.7 else -way
                for k in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    # Favor 1-block solid stepping stones (60%) and 1-block thin (25%), plus 2-block landing (15%).
                    r = random.random()
                    if r < 0.60:
                        floor = solid_1[random.integers(len(solid_1))]
                    elif r < 0.85 and thin_1:
                        floor = thin_1[random.integers(len(thin_1))]
                    else:
                        floor = solid_23[random.integers(len(solid_23))] if solid_23 else solid_1[0]
                    # Alternate gentle horizontal stepping-stone hops (up=1..2, dist=2..3) and vertical hops (up=2..3, dist=2).
                    up = int(random.choice((1, 2, 2))) if here.floor.width == 1 else int(random.choice((2, 2, 3)))
                    max_d = 3 if (up <= 2 and here.floor.width >= 1) else 2
                    dist = int(random.integers(2, max_d + 1))
                    if k > 0 and random.random() < 0.25:
                        stone_way = -stone_way
                    leave = here.end(stone_way)
                    land_col = (leave.column + stone_way * dist) % COLUMNS
                    col = land_col if stone_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        stone_way = -stone_way
                        leave = here.end(stone_way)
                        land_col = (leave.column + stone_way * dist) % COLUMNS
                        col = land_col if stone_way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, stone_way)
                    if nxt is None:
                        break
                    # Optionally add a 2-3 block vertical pillar below 1-block solid stones (visually & physically like #..#..# pillars).
                    if not floor.thin and floor.width == 1 and random.random() < 0.65:
                        occupied = {cell for p in platforms for cell in p.cells()}
                        for dr in range(1, int(random.integers(2, 4))):
                            pr = nxt.row - dr
                            if pr <= START_ROW or (pr, nxt.column) in occupied:
                                break
                            # Keep clear of the jump corridor we just took.
                            if any(abs(pr - here.row) <= 1 and abs(nxt.column - c) <= 1 for _, c in here.cells()):
                                break
                            scenery.append(Platform(pr, nxt.column, wall_b))
                    here = nxt
                way = stone_way

            elif seg == "overhang_ledge":
                # Low-roof solid overhang with a wall-backed 1-block or 2-block step ledge at one side,
                # requiring Pit to jump up onto the wall-backed ledge and then hop back up-and-over onto the roof.
                if here.row + 8 > max_row - 3 or not solid_4:
                    continue
                wall_b = solid_1[random.integers(len(solid_1))]
                # Side of the screen for the vertical wall: right wall (col=15) or left wall (col=0).
                on_right = bool(random.random() < 0.5)
                if on_right:
                    base_col, ledge_col, wall_col, roof_col, jump_out_way = 10, 14, 15, 7, -1
                else:
                    base_col, ledge_col, wall_col, roof_col, jump_out_way = 2, 1, 0, 5, 1
                # Reach base floor (width 4) near the chosen side.
                in_way = 1 if (base_col + 2 >= here.column + here.floor.width // 2) else -1
                p_base = add_jump(here, here.row + 2, base_col, solid_4[random.integers(len(solid_4))], in_way)
                if p_base is None:
                    continue
                # Wall-backed 1-block ledge 3 rows above base, tucked directly against wall_col.
                ledge_f = solid_1[random.integers(len(solid_1))] if random.random() < 0.65 else (thin_1[0] if thin_1 else solid_1[0])
                p_ledge = add_jump(p_base, p_base.row + 3, ledge_col, ledge_f, -jump_out_way)
                if p_ledge is None:
                    here = p_base
                    continue
                # Roof platform 2 rows above the wall-backed ledge, back across the gap (width 4).
                p_roof = add_jump(p_ledge, p_ledge.row + 2, roof_col, solid_4[random.integers(len(solid_4))], jump_out_way)
                if p_roof is None:
                    here = p_ledge
                    continue
                # Add vertical wall column behind p_ledge and low-roof solid backing under p_roof.
                occupied = {cell for p in platforms for cell in p.cells()}
                for r_w in range(p_base.row + 1, min(max_row, p_roof.row + 2)):
                    if (r_w, wall_col) not in occupied:
                        scenery.append(Platform(r_w, wall_col, wall_b))
                # Overhang thickness 1 row below p_roof (staying clear of p_base headroom >= 3 blocks).
                if p_roof.row - 1 >= p_base.row + 4:
                    for c_r in range(p_roof.column, p_roof.column + p_roof.floor.width):
                        if (p_roof.row - 1, c_r) not in occupied:
                            scenery.append(Platform(p_roof.row - 1, c_r, wall_b))
                here, way = p_roof, jump_out_way

            elif seg == "narrow_thin":
                n_steps = int(random.integers(2, 5))
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    if random.random() < 0.55:
                        way = -way
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 3)))
                    floor = thin_2[random.integers(len(thin_2))] if (thin_2 and random.random() < 0.65) else (thin_1[0] if thin_1 else solid_1[0])
                    max_d = 3 if up <= 2 else 2
                    dist = int(random.integers(2, max_d + 1))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        way = -way
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

            elif seg == "wrap_jumps":
                n_steps = int(random.integers(3, 5))
                wrap_way = -1 if here.column < COLUMNS // 2 else 1
                for _ in range(n_steps):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 2, 3)))
                    pool_f = thin_2 if (thin_2 and random.random() < 0.5) else solid_23
                    floor = pool_f[random.integers(len(pool_f))]
                    max_d = 3 if (up <= 2 and here.floor.width <= 2) else 2
                    dist = int(random.integers(2, max(3, max_d + 1)))
                    leave = here.end(wrap_way)
                    land_col = (leave.column + wrap_way * dist) % COLUMNS
                    col = land_col if wrap_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        continue
                    nxt = add_jump(here, here.row + up, col, floor, wrap_way)
                    if nxt is None:
                        continue
                    here = nxt
                way = wrap_way

        if not ok or len(platforms) < min_platforms or here.row < min_row:
            continue

        if here.floor.width < 3 or here.floor.thin:
            exit_f = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
            leave = here.end(way)
            land_col = (leave.column + way * 2) % COLUMNS
            col = land_col if way > 0 else land_col - exit_f.width + 1
            if col < 0 or col + exit_f.width > COLUMNS:
                way = -way
                leave = here.end(way)
                land_col = (leave.column + way * 2) % COLUMNS
                col = land_col if way > 0 else land_col - exit_f.width + 1
            final = add_jump(here, min(max_row, here.row + 2), col, exit_f, way)
            if final is None:
                continue
            here = final

        far = here.end(way)
        door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        steps.append(Step(DOOR, way, Block(here.row, far.column - way), far))
        platforms.append(door)
        return Level(kind, seed, screens, tuple(platforms), tuple(steps), tuple(scenery))

    raise ValueError(f"{kind} seed {seed}: no {kind} level fit")


def _make_breakout(kind, seed):
    """3-4 screen Pure-Gym climbs emphasizing walled thick-overhang corner chimneys (left/right symmetric),
    floating solid roof blockers over thin floors, and high-elevation screen-wrap ledges."""
    random = np.random.default_rng([BREAKOUT_KEY, seed])
    screens = int(random.choice((3, 4)))
    top = screens * ROWS
    max_row = top - CEILING_ROWS
    min_row = (screens - 1) * ROWS + 1
    thin_1 = tuple(f for f in COMPOSITE_THIN if f.width == 1)
    thin_2 = tuple(f for f in COMPOSITE_THIN if f.width == 2)
    thin_4 = tuple(f for f in COMPOSITE_THIN if f.width == 4)
    solid_1 = COMPOSITE_SOLID_1
    solid_23 = tuple(f for f in COMPOSITE_SOLID if f.width in (2, 3))
    solid_4 = tuple(f for f in COMPOSITE_SOLID if f.width == 4)

    for _attempt in range(60):
        platforms, steps, scenery = [], [], []
        wall_b = solid_1[random.integers(len(solid_1))]
        # Start on a wide solid floor at START_ROW covering START_COLUMN.
        first_floor = solid_4[random.integers(len(solid_4))]
        start_chimney = bool(random.random() < 0.85)
        start_on_right = bool(random.random() < 0.5)
        first_col = START_COLUMN if (start_chimney and not start_on_right) else max(1, START_COLUMN - 1)
        here = Platform(START_ROW, first_col, first_floor)
        platforms.append(here)
        way = int(random.choice((-1, 1)))

        def add_jump(src, target_row, target_col, floor, jump_way, allow_tight=False):
            if target_row > max_row or target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(target_row, target_col, floor)
            if not allow_tight and any(_near(new, old) for old in platforms if old is not src):
                return None
            if allow_tight and any(new.cells() & old.cells() for old in platforms if old is not src):
                return None
            leave = src.end(jump_way)
            land = new.end(-jump_way)
            dist = ((land.column - leave.column) * jump_way) % COLUMNS
            up = new.row - src.row
            if up not in REACH:
                return None
            max_reach = REACH[up][1 if jump_way < 0 else 2]
            if src.floor.width == 1:
                max_reach = min(max_reach, 3 if up <= 2 else 2)
            elif src.floor.width == 2:
                max_reach = min(max_reach, 3 if up <= 2 else 2)
            if not (1 <= dist <= max_reach):
                return None
            size = SHORT if dist <= 2 else (MEDIUM if dist <= 4 else LONG)
            step = Step(JUMP, jump_way, leave, land, size)
            if not allow_tight:
                corridor = _corridor(step, (src, new))
                if any(_inside(old, corridor) for old in platforms if old is not src):
                    return None
            steps.append(step)
            platforms.append(new)
            return new

        def add_walk(src, target_col, floor, walk_way):
            if target_col < 0 or target_col + floor.width > COLUMNS:
                return None
            new = Platform(src.row, target_col, floor)
            if any(new.cells() & old.cells() for old in platforms if old is not src):
                return None
            leave = src.end(walk_way)
            land = new.end(-walk_way)
            steps.append(Step(WALK, walk_way, leave, land, ""))
            platforms.append(new)
            return new

        def build_walled_chimney(base_plat, on_right, is_bottom=False):
            """Enclosed low-ceiling chamber with a 3-block vertical chimney next to the chosen wall
            and a 1-block wall-backed stepping ledge 3 rows above base_plat."""
            nonlocal here, way
            r0 = base_plat.row
            if r0 + 8 > max_row - 2:
                return False
            gap_w = int(random.choice((3, 3, 4)))  # 3-block (tight) or 4-block corner chimney
            thick = int(random.choice((2, 2, 1)))  # 2-row thick solid ceiling most of the time
            if on_right:
                wall_col, opp_wall = 15, 0
                ledge_col = 14
                roof_end = 14 - gap_w  # roof spans 1..roof_end (inclusive), e.g. 1..11 for gap_w=3
                roof_plat_col = max(1, roof_end - 3)
                jump_out_way = -1
            else:
                wall_col, opp_wall = 0, 15
                ledge_col = 1
                roof_start = 1 + gap_w  # roof spans roof_start..14, e.g. 4..14 for gap_w=3
                roof_plat_col = min(COLUMNS - 5, roof_start)
                jump_out_way = 1

            # Walk across base_plat.row until within jump reach of ledge_col.
            cur = base_plat
            if on_right:
                while cur.column + cur.floor.width < 12:
                    w_col = cur.column + cur.floor.width
                    w_floor = solid_4[random.integers(len(solid_4))] if w_col + 4 <= 15 else solid_23[0]
                    if w_col + w_floor.width > 15:
                        break
                    nxt = add_walk(cur, w_col, w_floor, 1)
                    if nxt is None:
                        break
                    cur = nxt
            else:
                while cur.column > 4:
                    w_floor = solid_4[random.integers(len(solid_4))] if cur.column - 4 >= 1 else solid_23[0]
                    w_col = cur.column - w_floor.width
                    if w_col < 1:
                        break
                    nxt = add_walk(cur, w_col, w_floor, -1)
                    if nxt is None:
                        break
                    cur = nxt

            # Wall-backed stepping block 3 rows above base, tucked against wall_col.
            ledge_f = solid_1[random.integers(len(solid_1))] if random.random() < 0.75 else (thin_1[0] if thin_1 else solid_1[0])
            p_ledge = add_jump(cur, r0 + 3, ledge_col, ledge_f, -jump_out_way, allow_tight=True)
            if p_ledge is None:
                return False
            # Roof landing platform 2 rows above ledge (r0 + 5), back across the chimney lip.
            p_roof = add_jump(p_ledge, r0 + 5, roof_plat_col, solid_4[random.integers(len(solid_4))], jump_out_way, allow_tight=True)
            if p_roof is None:
                return False

            occupied = {cell for p in platforms for cell in p.cells()}
            # On Screen 0, fill the full floor across r0 so Pit starts inside an enclosed chamber;
            # mid-climb, only extend floor toward the chimney wall so the entry jump stays unobstructed.
            floor_cols = range(COLUMNS) if is_bottom else (range(base_plat.column, COLUMNS) if on_right else range(0, base_plat.column + base_plat.floor.width))
            for c in floor_cols:
                if (r0, c) not in occupied:
                    scenery.append(Platform(r0, c, wall_b))
            # Outer side walls enclosing the chamber (from r0+1 up to r0+7).
            wall_cols = (wall_col, opp_wall) if is_bottom else (wall_col,)
            for rw in range(r0 + 1, min(max_row, r0 + 8)):
                for wc in wall_cols:
                    if (rw, wc) not in occupied:
                        scenery.append(Platform(rw, wc, wall_b))
            # Wide solid ceiling overhang (1 or 2 rows thick) from opp_wall to the chimney lip.
            c_range = range(1, roof_end + 1) if on_right else range(roof_start, 15)
            for dr in range(thick):
                rr = r0 + 5 - dr
                for c in c_range:
                    if (rr, c) not in occupied:
                        scenery.append(Platform(rr, c, wall_b))
            here, way = p_roof, jump_out_way
            return True

        # Segment 0: start with a walled thick-ceiling corner chimney right on Screen 0 (85% of seeds).
        if start_chimney:
            build_walled_chimney(here, start_on_right, is_bottom=True)

        last_seg = "chimney"
        for _ in range(10):
            if here.row >= max_row - 5:
                break
            choices = ["roof_blocker", "roof_blocker", "wrap_ledge", "wrap_ledge", "narrow_thin", "chimney"]
            if last_seg in choices and len(set(choices)) > 1:
                choices = [c for c in choices if c != last_seg]
            seg = choices[int(random.integers(len(choices)))]
            last_seg = seg

            if seg == "chimney":
                # Jump up onto a mid-stage floor and build another walled corner chimney.
                if here.row + 10 > max_row - 2:
                    continue
                on_right = bool(random.random() < 0.5)
                b_col = 8 if on_right else 4
                b_way = 1 if (b_col + 2 >= here.column + here.floor.width // 2) else -1
                p_base = add_jump(here, here.row + 2, b_col, solid_4[random.integers(len(solid_4))], b_way)
                if p_base is not None:
                    here = p_base
                    build_walled_chimney(here, on_right)

            elif seg == "roof_blocker":
                # Thin floor with a floating solid ceiling blocker offset 2-3 rows above, requiring a side/wrap jump around the lip.
                if here.row + 6 > max_row - 2 or not (thin_4 or thin_2):
                    continue
                tf = thin_4[random.integers(len(thin_4))] if (thin_4 and random.random() < 0.7) else thin_2[0]
                t_col = int(random.integers(3, COLUMNS - tf.width - 2))
                t_way = 1 if (t_col >= here.column) else -1
                p_thin = add_jump(here, here.row + 2, t_col, tf, t_way)
                if p_thin is None:
                    continue
                side = int(random.choice((-1, 1)))
                r_col = p_thin.column + side * int(random.choice((2, 3)))
                r_col = max(1, min(COLUMNS - 5, r_col))
                p_top = add_jump(p_thin, p_thin.row + 2, r_col, solid_4[random.integers(len(solid_4))], side)
                if p_top is None:
                    here = p_thin
                    continue
                # Follow up with a wrap or narrow jump off the top of the floating solid blocker.
                here, way = p_top, side

            elif seg == "wrap_ledge":
                # Forced screen-wrap jumps across the left/right edges (like Stage 2 992px & 2144px).
                wrap_way = -1 if here.column < COLUMNS // 2 else 1
                # First hop near the edge if not already close.
                for _ in range(int(random.integers(3, 6))):
                    if here.row + 3 > max_row - 3:
                        break
                    up = 2 if here.floor.width == 1 else int(random.choice((2, 2, 3)))
                    pool_f = thin_2 if (thin_2 and random.random() < 0.45) else solid_23
                    floor = pool_f[random.integers(len(pool_f))]
                    dist = int(random.integers(2, 4 if up <= 2 else 3))
                    leave = here.end(wrap_way)
                    land_col = (leave.column + wrap_way * dist) % COLUMNS
                    col = land_col if wrap_way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        continue
                    nxt = add_jump(here, here.row + up, col, floor, wrap_way)
                    if nxt is not None:
                        here = nxt
                way = wrap_way

            elif seg == "narrow_thin":
                for _ in range(int(random.integers(2, 4))):
                    if here.row + 3 > max_row - 3:
                        break
                    if random.random() < 0.5:
                        way = -way
                    up = int(random.choice((2, 2, 3)))
                    floor = thin_2[random.integers(len(thin_2))] if thin_2 else solid_1[0]
                    dist = int(random.integers(2, 4 if up <= 2 else 3))
                    leave = here.end(way)
                    land_col = (leave.column + way * dist) % COLUMNS
                    col = land_col if way > 0 else land_col - floor.width + 1
                    if col < 0 or col + floor.width > COLUMNS:
                        way = -way
                        leave = here.end(way)
                        land_col = (leave.column + way * dist) % COLUMNS
                        col = land_col if way > 0 else land_col - floor.width + 1
                    nxt = add_jump(here, here.row + up, col, floor, way)
                    if nxt is None:
                        break
                    here = nxt

        if len(platforms) < 8 or here.row < min_row:
            continue

        if here.floor.width < 3 or here.floor.thin:
            exit_f = COMPOSITE_SOLID_WIDE[random.integers(len(COMPOSITE_SOLID_WIDE))]
            leave = here.end(way)
            land_col = (leave.column + way * 2) % COLUMNS
            col = land_col if way > 0 else land_col - exit_f.width + 1
            if col < 0 or col + exit_f.width > COLUMNS:
                way = -way
                leave = here.end(way)
                land_col = (leave.column + way * 2) % COLUMNS
                col = land_col if way > 0 else land_col - exit_f.width + 1
            final = add_jump(here, min(max_row, here.row + 2), col, exit_f, way)
            if final is None:
                continue
            here = final

        far = here.end(way)
        door = Platform(here.row + EXIT_DOOR.height, far.column, EXIT_DOOR)
        steps.append(Step(DOOR, way, Block(here.row, far.column - way), far))
        platforms.append(door)
        return Level(kind, seed, screens, tuple(platforms), tuple(steps), tuple(scenery))

    raise ValueError(f"{kind} seed {seed}: no {kind} level fit")


def to_screens(level, door=True):
    """The level as level.install() wants it, with keep_exit false: our screens, bottom first, and an empty one above them.

    The empty screen is there because a stage of one screen alone comes up black. With door false the exit door is
    left out (the gym's battles, log run 117); the floor it stands on stays.
    """
    out = [[] for _ in range(level.screens + 1)]
    for platform in list(level.scenery) + [platform for platform in level.platforms if door or platform.floor is not EXIT_DOOR]:
        out[platform.row // ROWS].append(Piece(ROWS - 1 - platform.row % ROWS, platform.column, platform.floor.piece, platform.floor.colours))
    return out


def to_screens_w3(level, door=True):
    """Translate a procedural gym Level into World 3 (Skyworld) piece IDs for level.install_w3().

    Maps thin floors to Skyworld clouds (pieces 0x02..0x05), solid platforms/walls to Skyworld
    bricks (0x17, 0x0E, 0x0C, 0x16, 0x0D), and the exit door to World 3 exit door piece 0x10.
    """
    out = [[] for _ in range(level.screens + 1)]

    def add_piece(row_up, col, piece_id, colour=1):
        if row_up < 0 or row_up >= level.screens * ROWS or not (0 <= col < COLUMNS):
            return
        out[row_up // ROWS].append(Piece(ROWS - 1 - row_up % ROWS, col, piece_id, colour))

    for platform in list(level.scenery) + [p for p in level.platforms if door or p.floor is not EXIT_DOOR]:
        fl = platform.floor
        r, c = platform.row, platform.column
        if fl is EXIT_DOOR:
            add_piece(r, c, 0x10, 0)
            continue
        if fl.block < 0x40:
            continue  # skip decorative World-1 scenery
        w, h = fl.width, fl.height
        if fl.thin and h == 1:
            if w == 8:
                add_piece(r, c, 0x05, 1)
            elif w == 4:
                add_piece(r, c, 0x04, 1)
            elif w == 3:
                add_piece(r, c, 0x03, 1)
            elif w == 2:
                add_piece(r, c, 0x02, 1)
            else:
                # World 3 has no 1x1 cloud; place 1x1 solid sky-brick to preserve exact 1-block collision footprint.
                add_piece(r, c, 0x17, 1)
        else:
            if (w, h) == (4, 4):
                add_piece(r, c, 0x0D, 1)
            elif (w, h) == (2, 4):
                add_piece(r, c, 0x16, 1)
            elif (w, h) == (1, 4):
                add_piece(r, c, 0x0C, 1)
            elif (w, h) == (8, 1):
                add_piece(r, c, 0x0E, 1)
                add_piece(r, (c + 4) % COLUMNS, 0x0E, 1)
            elif (w, h) == (4, 2):
                add_piece(r, c, 0x0E, 1)
                add_piece(r - 1, c, 0x0E, 1)
            elif (w, h) == (4, 1):
                add_piece(r, c, 0x0E, 1)
            else:
                for dr in range(h):
                    for dc in range(w):
                        add_piece(r - dr, c + dc, 0x17, 1)
    return out


def picture(level):
    """The level as text, top first: # is a floor that holds him, = a thin floor, D the exit door, S the block he begins
    on, W a wall and p scenery he passes in front of."""
    marks = {}
    for platform in level.platforms:
        for row, column in platform.cells():
            marks[row, column] = "D" if platform.floor is EXIT_DOOR else "=" if platform.floor.thin else "#"
    for piece in level.scenery:
        for row, column in piece.cells():
            marks.setdefault((row, column), "W" if piece.floor in WALLS else "#" if piece.floor in CAVE_FLOORS + CHUTE_WALL_BLOCKS + UP_THROUGH_SOLID else "=" if piece.floor.thin else "p")
    marks[START_ROW, START_COLUMN] = "S"
    lines = []
    for row in range(level.screens * ROWS - 1, -1, -1):
        note = "  <- screen edge" if row % ROWS == 0 and row else ""
        lines.append(f"{row:3d} " + "".join(marks.get((row, column), ".") for column in range(COLUMNS)) + note)
    ways = ", ".join(f"{step.kind} {step.size} {step.up:+d}/{step.columns}".replace("  ", " ") for step in level.steps)
    return "\n".join(lines) + f"\nthe way up (rows up / columns along): {ways}"


if __name__ == "__main__":
    import sys
    print(picture(make_level(sys.argv[1], int(sys.argv[2]))))
