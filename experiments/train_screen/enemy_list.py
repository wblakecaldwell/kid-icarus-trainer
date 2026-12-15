"""Nearby enemies encoded as relative position, velocity, and one-hot kind beside the map.

Read from the game's table of objects from 0x0700: 8-byte entries, byte 0 down, byte 1 kind, byte
3 across; an entry not in use has 0 or 248 at byte 0. Pit is the entry at 0x0720, and 0x0728 holds his
flashing timer, so both are left out. Kinds 128 and above are left out too: they overlapped Pit's hitbox
on thousands of frames with almost no hits (likely arrows and visual effects).

For each of the MOST (12) nearest enemies, nearest first (by the larger of the two gaps), 5 numbers and one switch
per kind, each between -1 and 1 or 0 and 1:

    present      1, or 0 for an empty place in the list
    across gap   the enemy's across position less his, over 128 (the screen wraps, as the stage does)
    down gap     the enemy's down position less his down position less 4, over 120, as the game's hit test
                 at 0xDA09 measures it (log run 97); below 0 is above him
    moved        how far it moved across and down since his last choice, over 8, if the same entry held the
                 same kind then; 0 otherwise
    kind         one switch for each of KINDS, and one for any other kind, so that the network does not take
                 the kinds for amounts

KINDS are the values seen on stage 1 (log run 97): 16 and 17 low down (the blue snakes), 18 (short-lived, a
shot or a puff), 65, 66 and 67 (with the red fliers higher up), 104, 105 and 112 (near 1,150 to 1,350 pixels).
Which is which is not checked; a kind seen elsewhere gets the "other" switch. No hit boxes: the exact box of
each kind is a later step (log run 98).
"""

import numpy as np

TABLE = range(0x700, 0x800, 8)
NOT_ENEMIES = (0x720, 0x728)
EMPTY = (0, 248)
KINDS = (16, 17, 18, 65, 66, 67, 104, 105, 112)
# view.enemy_kinds 2: adds explicit classes for flying noses (106) and dropped hearts (107),
# which previously mapped to "other". Earlier models without this setting receive version 1.
KINDS_BY_VERSION = {1: KINDS, 2: KINDS + (106, 107)}
HEART = 107
ITEM_BASE = 0x750
ITEM_THERE = 0x751
ITEM_KIND = 0x752
ITEM_X = 0x753
ITEM_IS_THERE = 129
ITEM_LEAVES_SCREEN_AT = 225
MOST = 12          # max enemies encoded (stage 1 peaks around 8; fortresses add eggplants)
EACH = 5 + len(KINDS) + 1
NUMBERS = MOST * EACH


def ram(emulator):
    memory = emulator.memory()
    return bytes(memory[0]) + bytes(memory[0x400])


def _gap(a, b):
    return (int(a) - int(b) + 128) % 256 - 128


def enemies(memory):
    """{entry: (kind, across gap, down gap)} of every enemy in the table."""
    pit_y, pit_x = memory[0x720], memory[0x723]
    found = {}
    for base in TABLE:
        kind = memory[base + 1]
        if base in NOT_ENEMIES or memory[base] in EMPTY or kind >= 128:
            continue
        # across wraps round, as the stage does; down does not: the screen does not wrap (a gap of -156 is above him)
        found[base] = (kind, _gap(memory[base + 3], pit_x), int(memory[base]) - (int(pit_y) - 4))
    return found


def each(version=1):
    return 5 + len(KINDS_BY_VERSION[version]) + 1


def count(version=1):
    return MOST * each(version)


def numbers(now, before, version=1):
    """The list, as count(version) values. `now` and `before` are enemies() now and at his last choice (or None)."""
    kinds = KINDS_BY_VERSION[version]
    out = np.zeros((MOST, each(version)), np.float32)
    nearest = sorted(now.items(), key=lambda item: max(abs(item[1][1]), abs(item[1][2])))[:MOST]
    for place, (base, (kind, across, down)) in enumerate(nearest):
        out[place, 0] = 1
        out[place, 1] = across / 128
        out[place, 2] = np.clip(down / 120, -1, 1)
        if before and base in before and before[base][0] == kind:
            out[place, 3] = np.clip((across - before[base][1]) / 8, -1, 1)
            out[place, 4] = np.clip((down - before[base][2]) / 8, -1, 1)
        out[place, 5 + (kinds.index(kind) if kind in kinds else len(kinds))] = 1
    return out.reshape(-1)


ENTITY_FEATURES_V2 = 7
ENTITY_FEATURES_V3 = 9
ENTITY_FEATURES_V4 = 11    # entities_v3 (0..8) + per-entity relative acceleration (ax, ay)
DAMAGE_TABLE_PTR = 0x7F58  # 2-byte little-endian pointer to active world's 16-byte enemy contact damage table
HP_TABLE_OFFSET = 0x20     # initial enemy HP table sits 0x20 bytes before the contact damage table in cartridge RAM
DAMAGE_NORM_MAX = 4.0      # normalize contact damage by 4 (1 dmg -> 0.25, 2 dmg -> 0.50, 4+ -> 1.0)
HP_NORM_MAX = 10.0         # normalize live enemy HP by 10 (1 HP -> 0.1, 2 HP -> 0.2, 10 HP -> 1.0)


def enemy_tables(emulator):
    """Read the active world's 16-entry (damage_table, hp_table) indexed by (kind >> 3) from cartridge RAM."""
    memory = emulator.memory()
    top_block = memory.get(0x7C00)
    if top_block is None:
        return None, None
    ptr = int(top_block[DAMAGE_TABLE_PTR - 0x7C00]) | (int(top_block[DAMAGE_TABLE_PTR - 0x7C00 + 1]) << 8)
    hp_ptr = ptr - HP_TABLE_OFFSET
    if not (0x6000 <= hp_ptr and ptr + 16 <= 0x8000):
        return None, None

    def read_16(addr):
        page = addr & ~0x3FF
        off = addr & 0x3FF
        block = memory.get(page)
        if block is None:
            return None
        if off + 16 <= len(block):
            return block[off:off + 16]
        nxt = memory.get(page + 0x400)
        if nxt is None:
            return None
        return bytes(block[off:]) + bytes(nxt[:off + 16 - len(block)])

    return read_16(ptr), read_16(hp_ptr)


def enemy_combat_stats(ram_bytes, now, tables):
    """Return {base: (dmg_norm, hp_norm)} in [0, 1] for each active entry in `now`.

    Reads stage-agnostic per-family contact damage from the active world's RAM table (0x7F58)
    and live remaining enemy HP from object slot byte 7 (0x0707,X), falling back to the
    family's initial HP when byte 7 is unused (e.g., 1-HP enemies or dual-sprite objects).
    """
    dmg_table, hp_table = tables if tables is not None else (None, None)
    stats = {}
    for base, (kind, _across, _down) in now.items():
        if kind == HEART:
            stats[base] = (0.0, 0.0)
            continue
        fam = (int(kind) >> 3) & 0x0F
        raw_dmg = int(dmg_table[fam]) if dmg_table is not None else 1
        max_hp = int(hp_table[fam]) if hp_table is not None else 1
        if max_hp <= 1:
            live_hp = max_hp
        else:
            raw_hp = int(ram_bytes[base + 7])
            live_hp = raw_hp if 1 <= raw_hp <= max_hp else max_hp
        dmg_norm = float(np.clip(raw_dmg / DAMAGE_NORM_MAX, 0.0, 1.0))
        hp_norm = float(np.clip(live_hp / HP_NORM_MAX, 0.0, 1.0))
        stats[base] = (dmg_norm, hp_norm)
    return stats


def stage_item(memory):
    """Return (item_kind, across_gap, down_gap) for an active stage pickup at 0x0750 (Harp=0, Health Chalice=1), or None."""
    y = int(memory[ITEM_BASE])
    if int(memory[ITEM_THERE]) != ITEM_IS_THERE or y in EMPTY or y >= ITEM_LEAVES_SCREEN_AT:
        return None
    pit_y, pit_x = int(memory[0x720]), int(memory[0x723])
    return int(memory[ITEM_KIND]), _gap(memory[ITEM_X], pit_x), y - (pit_y - 4)


def arrows(memory):
    """Return list of (across_gap, down_gap) for active Pit arrows/projectiles (kind >= 128, excluding stage item slot 0x0750)."""
    pit_y, pit_x = memory[0x720], memory[0x723]
    found = []
    for base in TABLE:
        kind = memory[base + 1]
        if base in NOT_ENEMIES or base == ITEM_BASE or memory[base] in EMPTY or kind < 128:
            continue
        found.append((_gap(memory[base + 3], pit_x), int(memory[base]) - (int(pit_y) - 4)))
    return found


def entities_v2(now, before):
    """Stage-agnostic permutation-invariant entity array of shape (MOST, 7) in [-1, 1].

    Each row: [present, across/128, down/120, rel_vx/8, rel_vy/8, is_heart, is_hostile].
    """
    out = np.zeros((MOST, ENTITY_FEATURES_V2), np.float32)
    nearest = sorted(now.items(), key=lambda item: max(abs(item[1][1]), abs(item[1][2])))[:MOST]
    for place, (base, (kind, across, down)) in enumerate(nearest):
        out[place, 0] = 1.0
        out[place, 1] = np.clip(across / 128.0, -1.0, 1.0)
        out[place, 2] = np.clip(down / 120.0, -1.0, 1.0)
        if before and base in before and before[base][0] == kind:
            out[place, 3] = np.clip(_gap(across, before[base][1]) / 8.0, -1.0, 1.0)
            out[place, 4] = np.clip((down - before[base][2]) / 8.0, -1.0, 1.0)
        if kind == HEART:
            out[place, 5] = 1.0
        else:
            out[place, 6] = 1.0
    return out


def entities_v3(now, before, combat_stats=None):
    """Stage-agnostic permutation-invariant entity array of shape (MOST, 9) in [-1, 1].

    Columns 0..6 match entities_v2 exactly; columns 7..8 append normalized contact damage
    and live remaining enemy HP in [0, 1] (0.0 for hearts and empty slots).
    """
    out = np.zeros((MOST, ENTITY_FEATURES_V3), np.float32)
    nearest = sorted(now.items(), key=lambda item: max(abs(item[1][1]), abs(item[1][2])))[:MOST]
    for place, (base, (kind, across, down)) in enumerate(nearest):
        out[place, 0] = 1.0
        out[place, 1] = np.clip(across / 128.0, -1.0, 1.0)
        out[place, 2] = np.clip(down / 120.0, -1.0, 1.0)
        if before and base in before and before[base][0] == kind:
            out[place, 3] = np.clip(_gap(across, before[base][1]) / 8.0, -1.0, 1.0)
            out[place, 4] = np.clip((down - before[base][2]) / 8.0, -1.0, 1.0)
        if kind == HEART:
            out[place, 5] = 1.0
        else:
            out[place, 6] = 1.0
            if combat_stats and base in combat_stats:
                out[place, 7], out[place, 8] = combat_stats[base]
    return out


def enemy_velocities(now, before):
    """Return {base: (kind, vx_px, vy_px)} for tracked entities present in both `now` and `before`."""
    if not before:
        return {}
    vels = {}
    for base, (kind, across, down) in now.items():
        if base in before and before[base][0] == kind:
            vels[base] = (kind, _gap(across, before[base][1]), down - before[base][2])
    return vels


def entities_v4(now, before, vel_before=None, combat_stats=None):
    """Stage-agnostic permutation-invariant entity array of shape (MOST, 11) in [-1, 1].

    Columns 0..8 match entities_v3 exactly; columns 9..10 append normalized per-entity
    acceleration (ax/4, ay/4) so Pit can read curved trajectories (e.g. swooping fliers).
    """
    out = np.zeros((MOST, ENTITY_FEATURES_V4), np.float32)
    nearest = sorted(now.items(), key=lambda item: max(abs(item[1][1]), abs(item[1][2])))[:MOST]
    for place, (base, (kind, across, down)) in enumerate(nearest):
        out[place, 0] = 1.0
        out[place, 1] = np.clip(across / 128.0, -1.0, 1.0)
        out[place, 2] = np.clip(down / 120.0, -1.0, 1.0)
        vx_px = vy_px = None
        if before and base in before and before[base][0] == kind:
            vx_px = _gap(across, before[base][1])
            vy_px = down - before[base][2]
            out[place, 3] = np.clip(vx_px / 8.0, -1.0, 1.0)
            out[place, 4] = np.clip(vy_px / 8.0, -1.0, 1.0)
        if kind == HEART:
            out[place, 5] = 1.0
        else:
            out[place, 6] = 1.0
            if combat_stats and base in combat_stats:
                out[place, 7], out[place, 8] = combat_stats[base]
            if vx_px is not None and vel_before and base in vel_before and vel_before[base][0] == kind:
                out[place, 9] = np.clip((vx_px - vel_before[base][1]) / 4.0, -1.0, 1.0)
                out[place, 10] = np.clip((vy_px - vel_before[base][2]) / 4.0, -1.0, 1.0)
    return out


# The hit test the game's code uses for many enemies (0xDA09, log run 97): a hit when the across gap is under
# HIT_ACROSS and the down gap (as measured here) under HIT_DOWN. Drawn as two boxes, one round his point and one
# round each enemy's, each half those sizes each way, which overlap exactly when the test says hit. Not checked
# for every kind (log run 98): drawn for people to watch, never sent to the player.
HIT_ACROSS, HIT_DOWN = 8, 15
HIDDEN = 8   # the emulator's picture leaves out this many of the game's pixels at each edge


def with_boxes(screen, memory):
    """Overlay Pit's hitbox (white), enemy hitboxes (red), and heart pickups (green) onto a frame."""
    out = screen.copy()
    height, width = out.shape[:2]

    def box(x, y, colour):
        left, right = x - HIT_ACROSS // 2 - HIDDEN, x + HIT_ACROSS // 2 - HIDDEN
        top, bottom = y - HIT_DOWN // 2 - HIDDEN, y + (HIT_DOWN + 1) // 2 - HIDDEN
        for column in range(left, right + 1):
            for row in (top, bottom):
                if 0 <= row < height and 0 <= column < width:
                    out[row, column] = colour
        for row in range(top, bottom + 1):
            for column in (left, right):
                if 0 <= row < height and 0 <= column < width:
                    out[row, column] = colour
    pit_x, pit_y = int(memory[0x723]), int(memory[0x720]) - 4
    if memory[0x721]:
        box(pit_x, pit_y, (255, 255, 255))
    for base in enemies(memory):
        box(int(memory[base + 3]), int(memory[base]), (40, 220, 40) if memory[base + 1] == HEART else (255, 40, 40))
    if stage_item(memory) is not None:
        box(int(memory[ITEM_X]), int(memory[ITEM_BASE]), (255, 215, 40))
    return out
