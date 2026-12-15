"""Arena layouts and complete NES Kid Icarus enemy wave roster for the Wave Arena gym."""

from dataclasses import dataclass

from experiments.fake_levels import level

# Unified non-scrolling horizontal-wrap arena layout:
# - Unbroken solid floor along the bottom (Pit can perpetually run left/right wrapping around).
# - Zero side walls (columns 0 and 15 completely open above the floor).
# - Mixed solid (hard) and thin (fall-through) platforms on 3 jumpable tiers (3-row spacing).

WORLD1_ARENA_PIECES = (
    # Bottom firm floor (row 13, cols 0..15)
    level.Piece(13, 0, level.EIGHT_BLOCKS, 3),
    level.Piece(13, 8, level.EIGHT_BLOCKS, 3),
    # Tier 1 (row 10): 4-wide thin fall-through (left) + 4-wide hard solid brick (right)
    level.Piece(10, 1, 0x02, 1),
    level.Piece(10, 11, 0x03, 3),
    # Tier 2 (row 7): 4-wide thin fall-through (center)
    level.Piece(7, 6, 0x02, 1),
    # Tier 3 (row 4): 4-wide hard solid brick (left) + 4-wide thin fall-through (right)
    level.Piece(4, 1, 0x03, 3),
    level.Piece(4, 11, 0x02, 1),
)

WORLD3_ARENA_PIECES = (
    # Bottom firm Skyworld marble floor (row 13, cols 0..15)
    level.Piece(13, 0, 0x0E, 1),
    level.Piece(13, 4, 0x0E, 1),
    level.Piece(13, 8, 0x0E, 1),
    level.Piece(13, 12, 0x0E, 1),
    # Tier 1 (row 10): 4-wide thin cloud (left) + 4-wide hard marble (right)
    level.Piece(10, 1, 0x04, 1),
    level.Piece(10, 11, 0x0E, 1),
    # Tier 2 (row 7): 4-wide thin cloud (center)
    level.Piece(7, 6, 0x04, 1),
    # Tier 3 (row 4): 4-wide hard marble (left) + 4-wide thin cloud (right)
    level.Piece(4, 1, 0x0E, 1),
    level.Piece(4, 11, 0x04, 1),
)

# Fortress rooms are 12 rows tall (rows 0..11) with identical 3-row tier spacing and open sides.
FORTRESS_ARENA_PIECES = (
    # Bottom firm Fortress floor (row 11, cols 0..15)
    (11, 0, 0x05, 1),
    (11, 4, 0x05, 1),
    (11, 8, 0x05, 1),
    (11, 12, 0x05, 1),
    # Tier 1 (row 8): 4-wide thin ledge (left) + 4-wide hard brick (right)
    (8, 1, 0x0F, 1),
    (8, 11, 0x05, 1),
    # Tier 2 (row 5): 4-wide thin ledge (center)
    (5, 6, 0x0F, 1),
    # Tier 3 (row 2): 4-wide hard brick (left) + 4-wide thin ledge (right)
    (2, 1, 0x05, 1),
    (2, 11, 0x0F, 1),
)


@dataclass(frozen=True)
class WaveSpec:
    """Definition of one enemy wave in the Wave Arena gauntlet."""

    name: str
    world: str                              # "world1", "world3", or "fortress"
    mode: str                               # "ground_drip", "flier", "direct_patrol", "reaper", "fortress_kill", "eggplant_wizard"
    count: int                              # kills required (or minions required for reaper)
    slots: tuple[int, ...] = ()             # primary enemy object RAM slots (0x07xx)
    alive_kinds: tuple[int, ...] = ()       # exact living enemy kind IDs (excludes dropped hearts & death puffs)
    table_slot: int | None = None           # 0 (t0) or 2 (t2) for table-spawned waves
    table_val: int = 0                      # enemy family byte written to ENEMY_TABLES[table_slot]
    direct_spawns: tuple[tuple[int, int, int, int, int, int], ...] = ()  # (y, kind, state, x, vx, hp)
    fortress_enemy: int = 0                 # fortress room enemy byte (0x7130)
    trim_slots: tuple[int, ...] = ()        # extra fortress slots cleared immediately after spawn
    reaper_hits_needed: int = 2             # arrow hits required on Reaper
    subtitle: str = ""                      # short objective cue shown on intro banner


WAVES: tuple[WaveSpec, ...] = (
    # --- World 1: Underworld ---
    WaveSpec(
        name="Shemum",
        world="world1",
        mode="ground_drip",
        count=4,
        slots=(0x7C0, 0x7C8, 0x7D0, 0x7D8),
        alive_kinds=(16, 17),
        table_slot=2,
        table_val=2,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Monoeye",
        world="world1",
        mode="flier",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(64, 65, 66),
        table_slot=0,
        table_val=8,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Nettler",
        world="world1",
        mode="direct_patrol",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(40, 41),
        direct_spawns=(
            (203, 0x29, 0x0A, 184, 0xFC, 2),
            (155, 0x29, 0x0A, 204, 0xFC, 2),
            (107, 0x29, 0x05, 118, 0x04, 2),
            (59, 0x29, 0x05, 44, 0x04, 2),
        ),
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="McGoo",
        world="world1",
        mode="ground_drip",
        count=4,
        slots=(0x7C0, 0x7D0),
        alive_kinds=(24, 25),
        table_slot=2,
        table_val=3,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Komayto",
        world="world1",
        mode="flier",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(80, 81, 82),
        table_slot=0,
        table_val=10,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Reaper",
        world="world1",
        mode="reaper",
        count=4,
        slots=(0x760,),
        alive_kinds=(104, 105, 106),
        reaper_hits_needed=2,
        subtitle="2 ARROWS + 4 MINIONS",
    ),
    # --- World 3: Skyworld ---
    WaveSpec(
        name="Totem",
        world="world3",
        mode="ground_drip",
        count=4,
        slots=(0x7C0, 0x7D0),
        alive_kinds=(24, 25),
        table_slot=2,
        table_val=3,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Zuree",
        world="world3",
        mode="flier",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(64, 65, 66),
        table_slot=0,
        table_val=8,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Moila",
        world="world3",
        mode="flier",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(80, 81, 82),
        table_slot=0,
        table_val=10,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Syren",
        world="world3",
        mode="flier",
        count=2,
        slots=(0x760,),
        alive_kinds=(88, 89, 90),
        table_slot=0,
        table_val=11,
        subtitle="KILL ALL 2",
    ),
    WaveSpec(
        name="Daphne",
        world="world3",
        mode="flier",
        count=2,
        slots=(0x760, 0x780),
        alive_kinds=(96, 97),
        table_slot=0,
        table_val=12,
        subtitle="KILL ALL 2",
    ),
    # --- Fortress ---
    WaveSpec(
        name="Shulm",
        world="fortress",
        mode="fortress_kill",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x7A0),
        alive_kinds=(81, 82),
        fortress_enemy=0x22,
        trim_slots=(0x7B0, 0x7C0, 0x7D0),
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Tros",
        world="fortress",
        mode="fortress_kill",
        count=4,
        slots=(0x760, 0x770, 0x780, 0x790),
        alive_kinds=(65, 66),
        fortress_enemy=0x44,
        subtitle="KILL ALL 4",
    ),
    WaveSpec(
        name="Eggplant Wizard",
        world="fortress",
        mode="eggplant_wizard",
        count=1,
        slots=(0x780,),
        alive_kinds=(104, 105),
        fortress_enemy=0x60,
        trim_slots=(0x760, 0x778),
        subtitle="DEFEAT HIM!",
    ),
)
