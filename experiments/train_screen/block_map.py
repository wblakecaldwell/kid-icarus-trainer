"""The "map" view: structured 18x16 centered block grid and six scalar state features.

The game's world is made of blocks 16 pixels square. The map is 18 rows by 16
columns of them, centred on Pit: the box his feet are in is always row 10,
column 8 (counting from 0), with 10 rows above that row and 7 below. It covers
the whole width of the screen, rolled round, as the stage wraps from one side
to the other. Each box is one of:

    nothing      empty, or drawn scenery he passes through (bushes, columns)
    solid        he stands on it, and it stops him from the side and from below
    thin floor   he stands on it, or crouches through it
    door         a door: the exit door or the door to a side room
    stood here   empty, and his feet were in it while he stood, earlier in this attempt (D-020)
    off screen   outside what the screen shows now; below the screen is death

It is sent as five layers of 0 or 1, one for each kind but "nothing" (a box
that is 0 in all five is nothing), so that the network does not take the
kinds for amounts. A door is a door even where he has stood. A box off the
screen is only that: what is in it is not shown, as the screen does not show it.

The six numbers, each scaled to between -1 and 1: where his feet are inside
their box, across and up (0 to 15 pixels); how far he moved since the last
choice, across and up (pixels, a jump is up to about 8); how far his feet are
above the bottom of the screen; his health.

The blocks come from the stage's layout in the game's memory (the list of
screens experiments/fake_levels/level.py writes the gym's levels into), read
when an attempt begins. Which blocks stop him is from log runs 49 and 64; a
block not listed below is taken as one he passes through. On the gym's levels
every block is listed. On the real stage 1, 47 blocks of six kinds never tried
(03, 09, 0c, 0d, 0e, 10; log run 80; the 75 of log run 74 could not be made
again) are treated as empty decoration.

The door Pit comes out of at the start of the real stage 1 is piece 25
(blocks 51 over 52); the exit door is piece 24, as in the gym, and the gym's
levels never hold piece 25 (gym_maker.py). With the setting view.start_door
"solid", piece 25 (closed start door) is rendered as a solid wall. The default, "door",
is kept for backwards compatibility with experiment 020.
"""

import numpy as np

from experiments.fake_levels import level as levels
from src import state as states

SOLID_BLOCKS = {0x51, 0x53, 0x54, 0x55, 0x56, 0x58, 0x59, 0x5A, 0x5B, 0x5C}
THIN_BLOCKS = {0x40, 0x48}
DOOR_BLOCKS = {0x50, 0x29, 0x51, 0x52}   # piece 24 (the exit door) is blocks 50 over 29; piece 25, also a door, 51 over 52
START_DOOR_BLOCKS = {0x51, 0x52}         # piece 25: on the real stage 1, only the door he starts beside (log run 78)
NOTHING, SOLID, THIN, DOOR = 0, 1, 2, 3
STAGE_LISTS = 0x7BF0   # where each stage's list of screens is, two bytes a stage (log run 120)
STAGE_LISTS_W3 = 0x772B  # World 3 (Skyworld) stage screen lists in Cart RAM
PIECES_W3 = 0x77AD       # World 3 piece pointer table in Cart RAM
FORTRESS_MAP_GRID = 0x70AF   # 8x8 fortress room grid (2 bytes/room: template/type, door mask)
FORTRESS_ENEMY_TABLE = 0x7130  # 8x8 fortress enemy table (1 byte/room; 0xF0 = boss)
LAYERS = ("solid", "thin floor", "door", "stood here", "off screen")
ROWS_ABOVE, ROWS_BELOW, COLUMNS = 10, 7, 16    # rows above the row his feet are in, and below it
MAP_ROWS = ROWS_ABOVE + 1 + ROWS_BELOW
PIT_ROW, PIT_COLUMN = ROWS_ABOVE, COLUMNS // 2
BLOCK, SCREEN = 16, 240
FEET = 6            # his altitude reads this many pixels above the top of the block he stands on (generate.standing_altitude)
MOST_MOVE = 8       # pixels a step, for scaling his movement
NUMBERS = 6
NUMBERS_V2 = 10
NUMBERS_V4 = 18     # numbers_v2 (0..9) + 8 short-term temporal memory scalars (progress, stall pressure, hit decay, action EMAs)
NUMBERS_V5 = 22     # numbers_v4 (0..17) + goal_dx, goal_dy, wraps_horizontally, eggplant_cursed
LAYERS_V2 = 10      # 5 terrain layers + enemy_presence, enemy_vx, enemy_vy, heart_presence, arrow_presence
LAYERS_V3 = 12      # layers_v2 + enemy_damage, enemy_hp
LAYERS_V4 = 13      # layers_v3 + recent_dwell fading short-term occupancy trail
LAYERS_V5 = 16      # layers_v4 + ladder/portal (13), hazard lava/thorns (14), special ice/crumble/spring (15)


def kind_of(block, start_door="door"):
    if start_door == "solid" and block in START_DOOR_BLOCKS:
        return SOLID
    if block in DOOR_BLOCKS:
        return DOOR
    if block in SOLID_BLOCKS:
        return SOLID
    if block in THIN_BLOCKS:
        return THIN
    return NOTHING


def kind_of_universal(block, start_door="door"):
    """Hardware-exact universal block classification across Worlds 1-3 and Fortresses."""
    b = int(block)
    if start_door == "solid" and b in START_DOOR_BLOCKS:
        return SOLID
    if (0x20 <= b <= 0x2F) or b == 0x50 or (b in START_DOOR_BLOCKS and start_door != "solid") or b in (0x68, 0x69):
        return DOOR
    if 0x50 <= b <= 0x6F:
        return SOLID
    if (0x40 <= b <= 0x4F) or b >= 0x70:
        return THIN
    return NOTHING


def special_channels_from_raw(raw_grid, off_screen=None):
    """Map a (MAP_ROWS, COLUMNS) raw NES metatile grid into 3 obs_v5 special terrain channels:
    [0] ladder_portal: fortress semi-solid bridges (0x70+), upward ceiling doors/ladders (0x2E/0x2F), floor hatches (0x68/0x69)
    [1] hazard: lava / thorns / spikes (0x30..0x37) -> +1.0
    [2] special: slippery ice (0x48..0x4F) -> +0.5, crumbling/spawner solid (0x6E/0x6F) -> +1.0, hot spring (0x38..0x3F) -> -1.0
    """
    out = np.zeros((3, raw_grid.shape[0], raw_grid.shape[1]), np.float32)
    ladder = (raw_grid >= 0x70) | (raw_grid == 0x2E) | (raw_grid == 0x2F) | (raw_grid == 0x68) | (raw_grid == 0x69)
    hazard = (raw_grid >= 0x30) & (raw_grid <= 0x37)
    ice = (raw_grid >= 0x48) & (raw_grid <= 0x4F)
    crumble = (raw_grid == 0x6E) | (raw_grid == 0x6F)
    spring = (raw_grid >= 0x38) & (raw_grid <= 0x3F)
    out[0] = ladder.astype(np.float32)
    out[1] = hazard.astype(np.float32)
    out[2] = np.where(crumble, 1.0, np.where(ice, 0.5, np.where(spring, -1.0, 0.0))).astype(np.float32)
    if off_screen is not None:
        mask = (1.0 - off_screen.astype(np.float32))
        out *= mask[None, :, :]
    return out


class Memory:
    """The game's memory, read once, with byte lookups by address."""

    def __init__(self, emulator):
        self.blocks = [(start, block) for start, block in emulator.memory().items()]

    def __getitem__(self, address):
        for start, block in self.blocks:
            if start <= address < start + len(block):
                return block[address - start]
        raise KeyError(address)


def stage_blocks(emulator, start_door="door"):
    """The kind of every block of the stage in memory: rows up from the stage's bottom, by 16 columns.

    Supports World 1 (Underworld, 0x7BF0/0x7C7C) and World 3 (Skyworld, 0x772B/0x77AD) vertical stages.
    start_door is "door" or "solid": how piece 25, the door he starts beside on real stages, is shown."""
    memory = Memory(emulator)
    world = memory[0x012F]
    if world == 2:
        stage_lists_addr, pieces_addr, classify = STAGE_LISTS_W3, PIECES_W3, kind_of_universal
    else:
        stage_lists_addr, pieces_addr, classify = STAGE_LISTS, levels.PIECES, kind_of
    pieces = {}

    def piece_rows(piece):
        if piece not in pieces:
            address = memory[pieces_addr + 2 * piece] | memory[pieces_addr + 2 * piece + 1] << 8
            rows = []
            while memory[address] != 0xFF:
                count = memory[address]
                rows.append([memory[address + 1 + index] for index in range(count)])
                address += 1 + count
            pieces[piece] = rows
        return pieces[piece]

    stage = memory[0x0130]
    screens, entry = [], memory[stage_lists_addr + 2 * stage] | memory[stage_lists_addr + 2 * stage + 1] << 8
    while len(screens) < 64:
        pointer = memory[entry] | memory[entry + 1] << 8
        if pointer == 0xFFFF:
            break
        cells = np.zeros((levels.ROWS, levels.COLUMNS), np.uint8)
        address = pointer + 1
        while memory[address] != 0xFD:
            where, piece = memory[address], memory[address + 1]
            for down, row in enumerate(piece_rows(piece)):
                for across, block in enumerate(row):
                    if (where >> 4) + down < levels.ROWS and (where & 15) + across < levels.COLUMNS:
                        cells[(where >> 4) + down, (where & 15) + across] = classify(block, start_door)   # later pieces cover earlier ones
            address += 3
        screens.append(cells[::-1])   # bottom row first
        entry += 2
    return np.concatenate(screens) if screens else np.zeros((0, COLUMNS), np.uint8)


def stage_raw_blocks(emulator):
    """Raw NES metatile IDs for every block of a vertical stage in Cart RAM (World 1 or World 3), bottom row first."""
    memory = Memory(emulator)
    world = memory[0x012F]
    if world == 2:
        stage_lists_addr, pieces_addr = STAGE_LISTS_W3, PIECES_W3
    elif world == 0:
        stage_lists_addr, pieces_addr = STAGE_LISTS, levels.PIECES
    else:
        return np.zeros((0, COLUMNS), np.uint8)
    pieces = {}

    def piece_rows(piece):
        if piece not in pieces:
            address = memory[pieces_addr + 2 * piece] | memory[pieces_addr + 2 * piece + 1] << 8
            rows = []
            while memory[address] != 0xFF:
                count = memory[address]
                rows.append([memory[address + 1 + index] for index in range(count)])
                address += 1 + count
            pieces[piece] = rows
        return pieces[piece]

    stage = memory[0x0130]
    screens, entry = [], memory[stage_lists_addr + 2 * stage] | memory[stage_lists_addr + 2 * stage + 1] << 8
    while len(screens) < 64:
        pointer = memory[entry] | memory[entry + 1] << 8
        if pointer == 0xFFFF:
            break
        cells = np.zeros((levels.ROWS, levels.COLUMNS), np.uint8)
        address = pointer + 1
        while memory[address] != 0xFD:
            where, piece = memory[address], memory[address + 1]
            for down, row in enumerate(piece_rows(piece)):
                for across, block in enumerate(row):
                    if (where >> 4) + down < levels.ROWS and (where & 15) + across < levels.COLUMNS:
                        cells[(where >> 4) + down, (where & 15) + across] = block
            address += 3
        screens.append(cells[::-1])
        entry += 2
    return np.concatenate(screens) if screens else np.zeros((0, COLUMNS), np.uint8)


def raw_window_vertical(raw_blocks, reading):
    """Crop a (MAP_ROWS, COLUMNS) raw tile window centered on Pit for vertical stages (wraps horizontally)."""
    if len(raw_blocks) == 0:
        return np.zeros((MAP_ROWS, COLUMNS), np.uint8)
    up, across = feet(reading)
    row, column = up // BLOCK, (across // BLOCK) % COLUMNS
    rows = row + ROWS_ABOVE - np.arange(MAP_ROWS)
    columns = (column - PIT_COLUMN + np.arange(COLUMNS)) % COLUMNS
    inside = (rows >= 0) & (rows < len(raw_blocks))
    out = np.zeros((MAP_ROWS, COLUMNS), np.uint8)
    out[inside] = raw_blocks[rows[inside]][:, columns]
    return out


def live_base_and_raw(ram, reading, env_kind, start_door="solid"):
    """Build (base_layers (5, 18, 16), raw_window (18, 16)) directly from live WRAM 0x0500/0x0600 tile buffers.

    Used for non-wrapping World 2 (horizontal) and Fortresses (single-screen 12x16 rooms) so Pit sees
    live terrain, dynamically stamped 4-way fortress doors, crumbling blocks, lava, hot springs, and ice.
    """
    buf_a = np.frombuffer(ram, dtype=np.uint8, count=levels.ROWS * COLUMNS, offset=0x500).reshape(levels.ROWS, COLUMNS)
    base = np.zeros((len(LAYERS), MAP_ROWS, COLUMNS), np.uint8)
    raw_win = np.zeros((MAP_ROWS, COLUMNS), np.uint8)
    pit_r_scr = max(0, min(levels.ROWS - 1, (int(reading.y) - FEET) // BLOCK))

    if env_kind == "fortress":
        n_rows = 12
        pit_c_scr = max(0, min(COLUMNS - 1, (int(reading.x) + 4) // BLOCK))
        for r in range(MAP_ROWS):
            src_r = pit_r_scr + (r - PIT_ROW)
            for c in range(COLUMNS):
                src_c = pit_c_scr + (c - PIT_COLUMN)
                if 0 <= src_r < n_rows and 0 <= src_c < COLUMNS:
                    t = int(buf_a[src_r, src_c])
                    raw_win[r, c] = t
                    k = kind_of_universal(t, start_door="door")
                    if k == SOLID:
                        base[0, r, c] = 1
                    elif k == THIN:
                        base[1, r, c] = 1
                    elif k == DOOR:
                        base[2, r, c] = 1
                else:
                    base[4, r, c] = 1
        return base, raw_win

    # Horizontal World 2: stitch active left & right 15x16 screens from 0x0500 and 0x0600.
    buf_b = np.frombuffer(ram, dtype=np.uint8, count=levels.ROWS * COLUMNS, offset=0x600).reshape(levels.ROWS, COLUMNS)
    scr_cnt = int(ram[0x4D1])
    if (scr_cnt & 1) == 1:
        strip = np.concatenate([buf_a, buf_b], axis=1)
    else:
        strip = np.concatenate([buf_b, buf_a], axis=1)
    scroll_x = int(ram[0xFE])
    pit_strip_c = max(0, min(strip.shape[1] - 1, (scroll_x + int(reading.x) + 4) // BLOCK))
    vis_left = scroll_x // BLOCK
    vis_right = vis_left + COLUMNS
    for r in range(MAP_ROWS):
        src_r = pit_r_scr + (r - PIT_ROW)
        for c in range(COLUMNS):
            src_c = pit_strip_c + (c - PIT_COLUMN)
            if 0 <= src_r < levels.ROWS and vis_left <= src_c < min(vis_right, strip.shape[1]):
                t = int(strip[src_r, src_c])
                raw_win[r, c] = t
                k = kind_of_universal(t, start_door=start_door)
                if k == SOLID:
                    base[0, r, c] = 1
                elif k == THIN:
                    base[1, r, c] = 1
                elif k == DOOR:
                    base[2, r, c] = 1
            else:
                base[4, r, c] = 1
    return base, raw_win


def fortress_goal_vector(emulator, ram):
    """Return normalized (goal_dx, goal_dy) on the 8x8 fortress grid toward the hospital (if cursed) or boss room."""
    cur = int(ram[0x46])
    cur_r, cur_c = cur >> 3, cur & 7
    cursed = int(ram[0x6F]) != 0
    memory = Memory(emulator)
    targets = []
    try:
        if cursed:
            for idx in range(64):
                if memory[FORTRESS_MAP_GRID + 2 * idx] == 0x15:
                    targets.append((idx >> 3, idx & 7))
        if not targets:
            for idx in range(64):
                if memory[FORTRESS_ENEMY_TABLE + idx] == 0xF0:
                    targets.append((idx >> 3, idx & 7))
    except KeyError:
        return 0.0, 0.0
    if not targets:
        return 0.0, 0.0
    tr, tc = min(targets, key=lambda rc: abs(rc[0] - cur_r) + abs(rc[1] - cur_c))
    dx = float(tc - cur_c)
    dy = float(cur_r - tr)  # positive dy = upward on grid (matches vertical climb convention)
    norm = max(1.0, (dx * dx + dy * dy) ** 0.5)
    return float(np.clip(dx / norm, -1.0, 1.0)), float(np.clip(dy / norm, -1.0, 1.0))


def room_blocks(emulator, ptr=None, door_open=True):
    """Decode the active side room's 15x16 block grid from cartridge RAM (pointer at 0x0049..0x004A)."""
    memory = Memory(emulator)
    if ptr is None:
        ptr = memory[0x0049] | (memory[0x004A] << 8)
    if not (0x6000 <= ptr < 0x7FF0):
        return np.zeros((levels.ROWS, COLUMNS), np.uint8)
    pieces = {}

    def piece_rows(piece):
        if piece not in pieces:
            address = memory[levels.PIECES + 2 * piece] | (memory[levels.PIECES + 2 * piece + 1] << 8)
            rows = []
            while memory[address] != 0xFF:
                count = memory[address]
                rows.append([memory[address + 1 + index] for index in range(count)])
                address += 1 + count
            pieces[piece] = rows
        return pieces[piece]

    cells = np.zeros((levels.ROWS, COLUMNS), np.uint8)
    address = ptr + 1
    guard = 0
    while address + 2 < 0x8000 and memory[address] != 0xFD and guard < 64:
        where, piece = memory[address], memory[address + 1]
        for down, row in enumerate(piece_rows(piece)):
            for across, block in enumerate(row):
                if (where >> 4) + down < levels.ROWS and (where & 15) + across < COLUMNS:
                    kind = kind_of(block, "door")
                    if kind == DOOR and not door_open:
                        kind = SOLID
                    cells[(where >> 4) + down, (where & 15) + across] = kind
        address += 3
        guard += 1
    return cells[::-1]


def feet(reading):
    """His feet: altitude in pixels above the stage's bottom, and across in pixels (the middle of him)."""
    return reading.height + SCREEN - reading.y - FEET, reading.x + 4


def layers(blocks, stood, reading):
    """The map: (5, 18, 16) of 0 or 1. `stood` is the environment's record of the boxes his feet have been in."""
    up, across = feet(reading)
    row, column = up // BLOCK, (across // BLOCK) % COLUMNS
    out = np.zeros((len(LAYERS), MAP_ROWS, COLUMNS), np.uint8)
    rows = row + ROWS_ABOVE - np.arange(MAP_ROWS)                  # the stage's rows, top of the map first
    columns = (column - PIT_COLUMN + np.arange(COLUMNS)) % COLUMNS
    inside = (rows >= 0) & (rows < len(blocks))
    kinds = np.zeros((MAP_ROWS, COLUMNS), np.uint8)
    kinds[inside] = blocks[rows[inside]][:, columns]
    for layer, kind in enumerate((SOLID, THIN, DOOR)):
        out[layer] = kinds == kind
    been = np.zeros((MAP_ROWS, COLUMNS), bool)
    known = (rows >= 0) & (rows < len(stood))
    been[known] = stood[rows[known]][:, columns]
    out[3] = been & (kinds == NOTHING)
    middles = rows * BLOCK + BLOCK // 2 + FEET                      # a box's middle, as an altitude reading would read it
    out[4] = ((middles < reading.height) | (middles >= reading.height + SCREEN))[:, None]
    out[:4] *= 1 - out[4]   # what is off the screen is shown as off screen only: he is not told more than the screen shows
    return out


def numbers(reading, before, health_full):
    """The six numbers. `before` is the reading at his last choice (the same as `reading` when an attempt begins)."""
    up, across = feet(reading)
    was_up, was_across = feet(before)
    moved_across = (across - was_across + 128) % 256 - 128       # the screen wraps round
    return np.clip(np.array([
        (across % BLOCK) / (BLOCK - 1) * 2 - 1,
        (up % BLOCK) / (BLOCK - 1) * 2 - 1,
        moved_across / MOST_MOVE,
        (up - was_up) / MOST_MOVE,
        (up - reading.height) / SCREEN * 2 - 1,
        min(reading.health, health_full) / health_full * 2 - 1,
    ], np.float32), -1, 1)


def numbers_v2(reading, ram, health_full, in_room=False):
    """10-float v2 body state: sub-tile offset, hardware vx/vy, screen-bottom clearance,
    health, facing direction, grounded flag, invincibility timer, and side-room flag."""
    up, across = feet(reading)
    raw_vx = int(ram[0x1C])
    vx = raw_vx - 256 if raw_vx >= 128 else raw_vx
    raw_vy = int(ram[0x1D])
    vy = raw_vy - 256 if raw_vy >= 128 else raw_vy
    facing = 1.0 if raw_vx < 128 else -1.0
    grounded = 1.0 if int(ram[0x1E]) == 0 else -1.0
    iframes = min(int(ram[0x728]), 60) / 60.0
    return np.clip(np.array([
        (across % BLOCK) / (BLOCK - 1) * 2 - 1,
        (up % BLOCK) / (BLOCK - 1) * 2 - 1,
        vx / 8.0,
        vy / 24.0,
        (up - reading.height) / SCREEN * 2 - 1,
        min(reading.health, health_full) / health_full * 2 - 1,
        facing,
        grounded,
        iframes * 2.0 - 1.0,
        1.0 if in_room else -1.0,
    ], np.float32), -1.0, 1.0)


def layers_v2(base_layers, now_enemies, before_enemies, arrows):
    """Build 10-channel float32 map: 5 terrain layers + 5 stage-agnostic spatial entity channels.

    Channels 5..9: hostile presence, hostile rel vx, hostile rel vy, heart presence, Pit arrow presence.
    """
    out = np.zeros((LAYERS_V2, MAP_ROWS, COLUMNS), np.float32)
    out[:5] = base_layers.astype(np.float32)
    from experiments.train_screen import enemy_list
    for base, (kind, across, down) in now_enemies.items():
        col = int(round(PIT_COLUMN + across / BLOCK)) % COLUMNS
        row = int(round(PIT_ROW + down / BLOCK))
        if not (0 <= row < MAP_ROWS):
            continue
        if kind == enemy_list.HEART:
            out[8, row, col] = 1.0
        else:
            out[5, row, col] = 1.0
            if before_enemies and base in before_enemies and before_enemies[base][0] == kind:
                vx = np.clip(enemy_list._gap(across, before_enemies[base][1]) / 8.0, -1.0, 1.0)
                vy = np.clip((down - before_enemies[base][2]) / 8.0, -1.0, 1.0)
                out[6, row, col] = vx
                out[7, row, col] = vy
    for across, down in arrows:
        col = int(round(PIT_COLUMN + across / BLOCK)) % COLUMNS
        row = int(round(PIT_ROW + down / BLOCK))
        if 0 <= row < MAP_ROWS:
            out[9, row, col] = 1.0
    return out


def layers_v3(base_layers, now_enemies, before_enemies, arrows, combat_stats=None):
    """Build 12-channel float32 map: layers_v2 (0..9) + hostile contact damage (10) and live HP (11)."""
    out = np.zeros((LAYERS_V3, MAP_ROWS, COLUMNS), np.float32)
    out[:LAYERS_V2] = layers_v2(base_layers, now_enemies, before_enemies, arrows)
    if not combat_stats:
        return out
    from experiments.train_screen import enemy_list
    for base, (kind, across, down) in now_enemies.items():
        if kind == enemy_list.HEART or base not in combat_stats:
            continue
        col = int(round(PIT_COLUMN + across / BLOCK)) % COLUMNS
        row = int(round(PIT_ROW + down / BLOCK))
        if not (0 <= row < MAP_ROWS):
            continue
        dmg_norm, hp_norm = combat_stats[base]
        if dmg_norm > out[10, row, col]:
            out[10, row, col] = dmg_norm
        if hp_norm > out[11, row, col]:
            out[11, row, col] = hp_norm
    return out


def layers_v4(base_layers, now_enemies, before_enemies, arrows, combat_stats=None, recent_dwell=None, reading=None):
    """Build 13-channel float32 map: layers_v3 (0..11) + fading short-term dwell trail (12)."""
    out = np.zeros((LAYERS_V4, MAP_ROWS, COLUMNS), np.float32)
    out[:LAYERS_V3] = layers_v3(base_layers, now_enemies, before_enemies, arrows, combat_stats)
    if not recent_dwell or reading is None:
        return out
    up, across = feet(reading)
    pit_row, pit_col = up // BLOCK, (across // BLOCK) % COLUMNS
    off_screen = out[4]
    for (cell_row, cell_col), val in recent_dwell.items():
        r = pit_row + ROWS_ABOVE - cell_row
        if 0 <= r < MAP_ROWS:
            c = (cell_col - pit_col + PIT_COLUMN) % COLUMNS
            if off_screen[r, c] < 0.5 and val > out[12, r, c]:
                out[12, r, c] = min(float(val), 1.0)
    return out


def layers_v5(base_layers, now_enemies, before_enemies, arrows, combat_stats=None,
              recent_dwell=None, reading=None, raw_window=None, wraps=True):
    """Build 16-channel float32 map for obs_version 5:
    Channels 0..12 match layers_v4 exactly when wraps=True (preserving lossless v4->v5 widening).
    Channels 13..15 encode full-game special tiles: ladder/portal (13), hazard lava/thorns (14),
    and special terrain ice/crumble/hot-spring (15).
    When wraps=False (World 2 / Fortresses), entities/arrows/dwell do not wrap horizontally.
    """
    out = np.zeros((LAYERS_V5, MAP_ROWS, COLUMNS), np.float32)
    if wraps:
        out[:LAYERS_V4] = layers_v4(base_layers, now_enemies, before_enemies, arrows, combat_stats, recent_dwell, reading)
    else:
        out[:5] = base_layers.astype(np.float32)
        from experiments.train_screen import enemy_list
        for base, (kind, across, down) in now_enemies.items():
            col = int(round(PIT_COLUMN + across / BLOCK))
            row = int(round(PIT_ROW + down / BLOCK))
            if not (0 <= row < MAP_ROWS and 0 <= col < COLUMNS):
                continue
            if kind == enemy_list.HEART:
                out[8, row, col] = 1.0
            else:
                out[5, row, col] = 1.0
                if before_enemies and base in before_enemies and before_enemies[base][0] == kind:
                    vx = np.clip((across - before_enemies[base][1]) / 8.0, -1.0, 1.0)
                    vy = np.clip((down - before_enemies[base][2]) / 8.0, -1.0, 1.0)
                    out[6, row, col] = vx
                    out[7, row, col] = vy
                if combat_stats and base in combat_stats:
                    dmg_norm, hp_norm = combat_stats[base]
                    if dmg_norm > out[10, row, col]:
                        out[10, row, col] = dmg_norm
                    if hp_norm > out[11, row, col]:
                        out[11, row, col] = hp_norm
        for across, down in arrows:
            col = int(round(PIT_COLUMN + across / BLOCK))
            row = int(round(PIT_ROW + down / BLOCK))
            if 0 <= row < MAP_ROWS and 0 <= col < COLUMNS:
                out[9, row, col] = 1.0
        if recent_dwell and reading is not None:
            up, across = feet(reading)
            pit_row, pit_col = up // BLOCK, across // BLOCK
            off_screen = out[4]
            for (cell_row, cell_col), val in recent_dwell.items():
                r = pit_row + ROWS_ABOVE - cell_row
                c = cell_col - pit_col + PIT_COLUMN
                if 0 <= r < MAP_ROWS and 0 <= c < COLUMNS and off_screen[r, c] < 0.5 and val > out[12, r, c]:
                    out[12, r, c] = min(float(val), 1.0)
    if raw_window is not None:
        out[13:16] = special_channels_from_raw(raw_window, off_screen=out[4])
    return out


def numbers_v4(reading, ram, health_full, in_room=False, memory_scalars=None):
    """18-float v4 body + short-term temporal memory state: numbers_v2 (0..9) + 8 memory scalars (10..17)."""
    out = np.zeros(NUMBERS_V4, np.float32)
    out[:NUMBERS_V2] = numbers_v2(reading, ram, health_full, in_room=in_room)
    if memory_scalars is not None:
        out[NUMBERS_V2:] = np.clip(np.asarray(memory_scalars, dtype=np.float32), -1.0, 1.0)
    return out


def numbers_v5(reading, ram, health_full, in_room=False, memory_scalars=None,
               goal_dx=0.0, goal_dy=1.0, wraps=True, cursed=False):
    """22-float v5 full-game body + temporal + world-mode state:
    0..17 match numbers_v4; 18..21 append goal_dx, goal_dy, wraps_horizontally, eggplant_cursed."""
    out = np.zeros(NUMBERS_V5, np.float32)
    out[:NUMBERS_V4] = numbers_v4(reading, ram, health_full, in_room=in_room, memory_scalars=memory_scalars)
    out[18] = float(np.clip(goal_dx, -1.0, 1.0))
    out[19] = float(np.clip(goal_dy, -1.0, 1.0))
    out[20] = 1.0 if wraps else -1.0
    out[21] = 1.0 if cursed else -1.0
    return out
