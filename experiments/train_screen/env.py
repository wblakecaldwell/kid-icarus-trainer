"""Stages 1 and 2 as a training environment in which the player sees the screen.

What the player is shown: the last few pictures of the game, in the form
config.yaml's "view" asks for, plus two numbers (health and stage). In the
"two" form that is a sharp colour window near Pit and a small grey view of the
whole screen, both centred on him, with a layer on the small view marking the
blocks he has stood on this attempt (D-020). What it can do, every few frames:
one of eight button combinations, or, with "buttons: full" in config.yaml, any
combination the controller allows. The reward is set in config.yaml.
An attempt ends on death, on clearing a stage, or after a while with no new
height. Uses the foundation's emulator and state reader.
"""

import pickle
from collections import deque

import gymnasium as gym
import numpy as np

from experiments.train_screen import block_map
from src import state as states
from src.constants import constant
from src.emulator import Emulator

ACTIONS = [(), ("LEFT",), ("RIGHT",), ("A",), ("LEFT", "A"), ("RIGHT", "A"), ("B",), ("UP", "B")]
# Clean discrete action set (19 valid NES combinations: excludes invalid DOWN+A crouch-cancels-jump combos).
CLEAN_ACTIONS = [
    (),
    ("LEFT",),
    ("RIGHT",),
    ("DOWN",),
    ("A",),
    ("LEFT", "A"),
    ("RIGHT", "A"),
    ("B",),
    ("LEFT", "B"),
    ("RIGHT", "B"),
    ("UP", "B"),
    ("LEFT", "UP", "B"),
    ("RIGHT", "UP", "B"),
    ("A", "B"),
    ("LEFT", "A", "B"),
    ("RIGHT", "A", "B"),
    ("UP", "A", "B"),
    ("LEFT", "UP", "A", "B"),
    ("RIGHT", "UP", "A", "B"),
]
# Clean v2 discrete action set (20 actions): preserves CLEAN_ACTIONS (0..18) verbatim and appends
# standalone ("UP",) at index 19 for fortress ceiling ladders/doors (0x2E/0x2F).
CLEAN_ACTIONS_V2 = CLEAN_ACTIONS + [("UP",)]

# Full-game stage specifications keyed by legacy int (1, 2, 3) or "W-S" string ("1-1".."3-4").
STAGE_SPECS = {
    1: {"a0": 2, "stage_idx": 0, "mode": "vertical", "wraps": True, "label": "1-1", "target_px": 2635},
    2: {"a0": 2, "stage_idx": 1, "mode": "vertical", "wraps": True, "label": "1-2", "target_px": 3115},
    3: {"a0": 2, "stage_idx": 2, "mode": "vertical", "wraps": True, "label": "1-3", "target_px": 4560},
    "1-1": {"a0": 2, "stage_idx": 0, "mode": "vertical", "wraps": True, "label": "1-1", "target_px": 2635},
    "1-2": {"a0": 2, "stage_idx": 1, "mode": "vertical", "wraps": True, "label": "1-2", "target_px": 3115},
    "1-3": {"a0": 2, "stage_idx": 2, "mode": "vertical", "wraps": True, "label": "1-3", "target_px": 4560},
    "1-4": {"a0": 3, "stage_idx": 0, "mode": "fortress", "wraps": False, "label": "1-4", "target_px": 1920},
    "2-1": {"a0": 4, "stage_idx": 0, "mode": "horizontal", "wraps": False, "label": "2-1", "target_px": 6400},
    "2-2": {"a0": 4, "stage_idx": 1, "mode": "horizontal", "wraps": False, "label": "2-2", "target_px": 7424},
    "2-3": {"a0": 4, "stage_idx": 2, "mode": "horizontal", "wraps": False, "label": "2-3", "target_px": 7424},
    "2-4": {"a0": 5, "stage_idx": 0, "mode": "fortress", "wraps": False, "label": "2-4", "target_px": 2400},
    "3-1": {"a0": 6, "stage_idx": 0, "mode": "vertical", "wraps": True, "label": "3-1", "target_px": 2400},
    "3-2": {"a0": 6, "stage_idx": 1, "mode": "vertical", "wraps": True, "label": "3-2", "target_px": 3120},
    "3-3": {"a0": 6, "stage_idx": 2, "mode": "vertical", "wraps": True, "label": "3-3", "target_px": 3600},
    "3-4": {"a0": 7, "stage_idx": 0, "mode": "fortress", "wraps": False, "label": "3-4", "target_px": 2880},
}


def resolve_stage_spec(stage):
    if stage in STAGE_SPECS:
        return STAGE_SPECS[stage]
    key = str(stage)
    if key in STAGE_SPECS:
        return STAGE_SPECS[key]
    try:
        ival = int(stage)
        if ival in STAGE_SPECS:
            return STAGE_SPECS[ival]
    except (TypeError, ValueError):
        pass
    raise ValueError(f"unknown stage spec: {stage!r}")
# Full controller action space: 4 factored choices, 36 combinations (Start/Select excluded).
# Start and Select are left out. ACTIONS above is the earlier set of eight, which older players use.
SIDEWAYS, UP_OR_DOWN = ((), ("LEFT",), ("RIGHT",)), ((), ("UP",), ("DOWN",))
FULL_CHOICES = (len(SIDEWAYS), len(UP_OR_DOWN), 2, 2)  # sideways; aim up or crouch; jump or not; shoot or not
START = (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320))
SCREEN = 240

# The game's slot for an item lying in the stage, and its count of hammers. Found by
# experiments/probes/probe_harp.py (experiments/log.md run 27); stages 1 and 2 only.
ITEM_DOWN, ITEM_THERE, ITEM_KIND, HAMMERS = 0x0750, 0x0751, 0x0752, 0x014F
ITEM_IS_THERE, HARP, ITEM_LEAVES_SCREEN_AT = 129, 0, 225
BACKGROUND_BRIGHTNESS = 40  # red + green + blue at or below this is the black background of stages 1 and 2
FLOOR_GAP_PIXELS = 6        # this many background pixels in a row under his feet is a gap between platforms
SAME_PLATFORM_BLOCKS = 6    # how far along a level to look for a block he has stood in before


def shrink(frame):
    """Half size, grey: enough to see platforms, enemies and doors."""
    return frame[::2, ::2].mean(axis=2).astype(np.uint8)


# The centred view. The console's picture is 256 wide, of which the emulator shows
# the middle 240, and the stage wraps round from one side to the other.
FULL_WIDTH, HIDDEN_EDGE = 256, 8
ABOVE, BELOW = 176, 112  # how much is shown above and below Pit, in game pixels
NOT_VISIBLE = (72, 72, 96)  # a dull colour for anything outside the game's picture


def centred(frame, x, y, shrink_by=2):
    """Colour, with Pit always at the same spot; half size unless told otherwise.

    Sideways the picture is rolled round, as the stage itself wraps, so what is
    just off one edge appears where it really is. Up and down it is cut to a
    window around Pit, with more shown above him than below.
    """
    height = frame.shape[0]
    wide = np.empty((height, FULL_WIDTH, 3), np.uint8)
    wide[:] = NOT_VISIBLE
    wide[:, HIDDEN_EDGE:HIDDEN_EDGE + frame.shape[1]] = frame
    wide = np.roll(wide, FULL_WIDTH // 2 - (x + 4), axis=1)  # x + 4 is the middle of Pit
    out = np.empty((ABOVE + BELOW, FULL_WIDTH, 3), np.uint8)
    out[:] = NOT_VISIBLE
    top = (y - 12) - ABOVE  # y - 12 is the middle of Pit, in rows of the picture
    first, last = max(top, 0), min(top + ABOVE + BELOW, height)
    if last > first:
        out[first - top:last - top] = wide[first:last]
    return out[::shrink_by, ::shrink_by]


# Two-picture view: full-res color near window plus quarter-res grayscale far view.
NEAR_SIDE, NEAR_ABOVE, NEAR_BELOW = 56, 80, 48  # game pixels shown to each side of Pit, above him and below him
FAR_SHRINK = 4
FAR_ROWS, FAR_COLUMNS = (ABOVE + BELOW) // FAR_SHRINK, FULL_WIDTH // FAR_SHRINK
MOST_BLOCK_ROWS = 512  # more rows of blocks than any stage is tall


def two_views(frame, x, y):
    """The near view (colour layers, rows, columns) and the far view (one grey layer, rows, columns)."""
    full = centred(frame, x, y, 1)
    middle = FULL_WIDTH // 2
    near = full[ABOVE - NEAR_ABOVE:ABOVE + NEAR_BELOW, middle - NEAR_SIDE:middle + NEAR_SIDE]
    far = full.reshape(FAR_ROWS, FAR_SHRINK, FAR_COLUMNS, FAR_SHRINK, 3).mean(axis=(1, 3, 4)).astype(np.uint8)
    return near.transpose(2, 0, 1), far[None]


# Wide view: 4x larger near window at half resolution (same tensor shape as "two").
WIDE_SIDE, WIDE_ABOVE, WIDE_BELOW, WIDE_SHRINK = 112, 144, 112, 2  # game pixels, as NEAR_SIDE and the rest are


def wide_views(frame, x, y):
    """As two_views, with the near view wider and taller and at half detail. Same shapes as two_views gives."""
    full = centred(frame, x, y, 1)
    middle = FULL_WIDTH // 2
    near = full[ABOVE - WIDE_ABOVE:ABOVE + WIDE_BELOW, middle - WIDE_SIDE:middle + WIDE_SIDE].astype(np.float32)
    rows, columns = near.shape[0] // WIDE_SHRINK, near.shape[1] // WIDE_SHRINK
    near = near.reshape(rows, WIDE_SHRINK, columns, WIDE_SHRINK, 3).mean(axis=(1, 3)).round().astype(np.uint8)
    far = full.reshape(FAR_ROWS, FAR_SHRINK, FAR_COLUMNS, FAR_SHRINK, 3).mean(axis=(1, 3, 4)).astype(np.uint8)
    return near.transpose(2, 0, 1), far[None]


def wide_full_views(frame, x, y):
    """Same wider area as wide_views at full 1:1 pixel detail (4x pixels). Far view is unchanged."""
    full = centred(frame, x, y, 1)
    middle = FULL_WIDTH // 2
    near = full[ABOVE - WIDE_ABOVE:ABOVE + WIDE_BELOW, middle - WIDE_SIDE:middle + WIDE_SIDE]
    far = full.reshape(FAR_ROWS, FAR_SHRINK, FAR_COLUMNS, FAR_SHRINK, 3).mean(axis=(1, 3, 4)).astype(np.uint8)
    return near.transpose(2, 0, 1), far[None]


# Views that send a near and a far picture, and the rows and columns of each one's near picture. The far picture
# is the same in all of them. "two" and "wide" send the same number of dots; "wide-full" sends four times as many.
NEAR_AND_FAR = {"two": two_views, "wide": wide_views, "wide-full": wide_full_views}


def map_spaces(view=None):
    """Observation spaces for the structured "map" view (v1 legacy, v2, v3, v4 temporal-memory, or v5 full-game)."""
    from experiments.train_screen import block_map, enemy_list
    view = view or {}
    obs_version = view.get("obs_version", 1)
    if obs_version >= 5:
        return {
            "map": gym.spaces.Box(-1.0, 1.0, (block_map.LAYERS_V5, block_map.MAP_ROWS, block_map.COLUMNS), np.float32),
            "numbers": gym.spaces.Box(-1.0, 1.0, (block_map.NUMBERS_V5,), np.float32),
            "entities": gym.spaces.Box(-1.0, 1.0, (enemy_list.MOST, enemy_list.ENTITY_FEATURES_V5), np.float32),
        }
    if obs_version >= 4:
        return {
            "map": gym.spaces.Box(-1.0, 1.0, (block_map.LAYERS_V4, block_map.MAP_ROWS, block_map.COLUMNS), np.float32),
            "numbers": gym.spaces.Box(-1.0, 1.0, (block_map.NUMBERS_V4,), np.float32),
            "entities": gym.spaces.Box(-1.0, 1.0, (enemy_list.MOST, enemy_list.ENTITY_FEATURES_V4), np.float32),
        }
    if obs_version >= 3:
        return {
            "map": gym.spaces.Box(-1.0, 1.0, (block_map.LAYERS_V3, block_map.MAP_ROWS, block_map.COLUMNS), np.float32),
            "numbers": gym.spaces.Box(-1.0, 1.0, (block_map.NUMBERS_V2,), np.float32),
            "entities": gym.spaces.Box(-1.0, 1.0, (enemy_list.MOST, enemy_list.ENTITY_FEATURES_V3), np.float32),
        }
    if obs_version == 2:
        return {
            "map": gym.spaces.Box(-1.0, 1.0, (block_map.LAYERS_V2, block_map.MAP_ROWS, block_map.COLUMNS), np.float32),
            "numbers": gym.spaces.Box(-1.0, 1.0, (block_map.NUMBERS_V2,), np.float32),
            "entities": gym.spaces.Box(-1.0, 1.0, (enemy_list.MOST, enemy_list.ENTITY_FEATURES_V2), np.float32),
        }
    spaces = {"map": gym.spaces.Box(0, 1, (len(block_map.LAYERS), block_map.MAP_ROWS, block_map.COLUMNS), np.uint8),
              "numbers": gym.spaces.Box(-1.0, 1.0, (block_map.NUMBERS,), np.float32)}
    if view.get("enemies"):
        spaces["enemies"] = gym.spaces.Box(-1.0, 1.0, (enemy_list.count(view.get("enemy_kinds", 1)),), np.float32)
    return spaces
NEAR_SHAPES = {"two": (NEAR_ABOVE + NEAR_BELOW, 2 * NEAR_SIDE), "wide": (NEAR_ABOVE + NEAR_BELOW, 2 * NEAR_SIDE),
               "wide-full": (WIDE_ABOVE + WIDE_BELOW, 2 * WIDE_SIDE)}


START_ALTITUDE = 70  # how high Pit himself reads at the very start of a stage (240 less his place down the screen)


def starts_of(config):
    return config.get("starts", {})


class ScreenEnv(gym.Env):
    def __init__(self, config):
        self.config = config
        self.emulator = Emulator()
        self.plain_step = self.emulator.step  # kept apart: the video recorders wrap emulator.step to film every frame
        stage = config.get("starts", {}).get("stage", 1)
        self.stage_spec = resolve_stage_spec(stage)
        a0 = self.stage_spec["a0"]
        st_idx = self.stage_spec["stage_idx"]
        self.stage_mode = self.stage_spec["mode"]
        if a0 == 2 and st_idx == 0:
            for buttons, frames in START:
                self.emulator.step(buttons, frames)
        elif a0 == 2:
            # Legacy World 1 Stage 2 / Stage 3 boot path (exact frame parity with prior benchmarks).
            for buttons, frames in START[:3]:
                self.emulator.step(buttons, frames)
            self.emulator._data.memory.assign(constant("address_stage"), "|u1", st_idx)
            self.emulator.step(*START[3])
            for _ in range(START[4][1]):
                self.emulator.step((), 1)
                self.emulator._data.memory.assign(constant("address_stage"), "|u1", st_idx)
            if states.read(self.emulator).stage != st_idx:
                raise RuntimeError(f"the game did not begin stage {stage}")
        else:
            # Full-game boot via master area byte 0x00A0 + stage byte 0x0130 (Worlds 2, 3, and Fortresses 1-4..3-4).
            for buttons, frames in START[:3]:
                self.emulator.step(buttons, frames)
            self.emulator._data.memory.assign(0x00A0, "|u1", a0)
            self.emulator._data.memory.assign(constant("address_stage"), "|u1", st_idx)
            self.emulator.step(*START[3])
            target_status = 0x81 if self.stage_mode == "fortress" else 0x80
            for f in range(420):
                self.emulator.step((), 1)
                if f < 40:
                    self.emulator._data.memory.assign(0x00A0, "|u1", a0)
                    self.emulator._data.memory.assign(constant("address_stage"), "|u1", st_idx)
                mem = self.emulator.memory()
                raw_st = int(mem[0x400][0x321])
                if f > 200 and raw_st == target_status and self.emulator.screen().any():
                    break
            else:
                raise RuntimeError(f"the game did not begin stage {stage} (a0={a0}, st={st_idx})")
        self.start = self.emulator.save()
        bank = config["starts"]["bank"]
        self.bank = pickle.load(open(bank, "rb")) if bank else []
        self.reading = states.read(self.emulator)
        self.two = config.get("view", {}).get("style") in NEAR_AND_FAR
        self.map_view = config.get("view", {}).get("style") == "map"
        self.pictures = deque(maxlen=config["frames_seen"])
        seen = config["frames_seen"]
        if self.map_view:
            pictures = map_spaces(config.get("view"))
        elif self.two:
            pictures = {
                "near": gym.spaces.Box(0, 255, (seen * 3, *NEAR_SHAPES[config["view"]["style"]]), np.uint8),
                "far": gym.spaces.Box(0, 255, (seen + 1, FAR_ROWS, FAR_COLUMNS), np.uint8),  # the last layer is "been here"
            }
        else:
            layers, height, width = self._picture().shape
            pictures = {"screen": gym.spaces.Box(0, 255, (seen * layers, height, width), np.uint8)}
        self.observation_space = gym.spaces.Dict(
            pictures if self.map_view else {**pictures, "numbers": gym.spaces.Box(0.0, 1.0, (2,), np.float32)})
        self.buttons_mode = config.get("buttons", "eight")
        self.full_buttons = self.buttons_mode == "full"
        if self.buttons_mode == "full":
            self.action_space = gym.spaces.MultiDiscrete(FULL_CHOICES)
        elif self.buttons_mode == "clean_v2":
            self.action_space = gym.spaces.Discrete(len(CLEAN_ACTIONS_V2))
        elif self.buttons_mode == "clean":
            self.action_space = gym.spaces.Discrete(len(CLEAN_ACTIONS))
        else:
            self.action_space = gym.spaces.Discrete(len(ACTIONS))
        # Optional practice bands: sample snapshot starts inside chosen stage height intervals.
        self.practice = []
        if self.bank and starts_of(config).get("practice_share", 0.0) > 0:
            for index, snapshot in enumerate(self.bank):
                self.emulator.load(snapshot)
                reading = states.read(self.emulator)
                up = self.altitude(reading) - START_ALTITUDE
                if any(stage == reading.stage and low <= up <= high
                       for stage, low, high in starts_of(config).get("practice_bands", [])):
                    self.practice.append(index)
            self.emulator.load(self.start)

    def held(self, action):
        """The buttons a choice of the player's means."""
        mode = getattr(self, "buttons_mode", "full" if self.full_buttons else "eight")
        if mode == "clean_v2":
            return CLEAN_ACTIONS_V2[int(action)]
        if mode == "clean":
            return CLEAN_ACTIONS[int(action)]
        if mode != "full":
            return ACTIONS[int(action)]
        sideways, up_or_down, jump, shoot = (int(choice) for choice in action)
        return SIDEWAYS[sideways] + UP_OR_DOWN[up_or_down] + (("A",) if jump else ()) + (("B",) if shoot else ())

    def _observe(self):
        full = self.config["reward"]["full_health"]
        if self.map_view:
            return self._map(full)
        numbers = np.array([min(self.reading.health, full) / full, min(self.reading.stage, 12) / 12], np.float32)
        if self.two:
            return {"near": np.concatenate([near for near, _ in self.pictures]),
                    "far": np.concatenate([far for _, far in self.pictures] + [self._been_here()[None]]),
                    "numbers": numbers}
        return {"screen": np.concatenate(self.pictures), "numbers": numbers}

    def _block(self, reading):
        """The block Pit's feet are in: how far across the stage, and how far up it."""
        size = self.config["reward"].get("block_pixels", 16)
        return ((reading.x + 4) % FULL_WIDTH) // size, self.altitude(reading) // size

    def _been_here(self):
        """A layer the size of the far view, lit where Pit has stood this attempt (D-020).

        It lines up with the far view as it is now. Inside a side room it is blank:
        the record is of the stage, and is kept for when he comes back.
        """
        layer = np.zeros((FAR_ROWS, FAR_COLUMNS), np.uint8)
        if self.away_from is not None or self.reading.status != states.PLAYING:
            return layer
        size = self.config["reward"].get("block_pixels", 16)
        altitude, middle = self.altitude(self.reading), self.reading.x + 4
        lowest = max((altitude - BELOW) // size - 1, 0)
        highest = min((altitude + ABOVE) // size + 1, MOST_BLOCK_ROWS - 1)
        for up, across in zip(*np.nonzero(self.stood[lowest:highest + 1])):
            top = ABOVE + 12 - ((lowest + up) * size + size - 1 - altitude)  # the row of the full-size centred picture
            left = (across * size - middle + FULL_WIDTH // 2) % FULL_WIDTH
            rows = np.arange(top, top + size, FAR_SHRINK) // FAR_SHRINK
            columns = (np.arange(left, left + size, FAR_SHRINK) // FAR_SHRINK) % FAR_COLUMNS
            rows = rows[(rows >= 0) & (rows < FAR_ROWS)]
            layer[np.ix_(rows, columns)] = 255
        return layer

    def _map(self, full):
        """The map view: the blocks round Pit and scalar state features, no pictures (block_map.py)."""
        from dataclasses import replace
        from experiments.train_screen import enemy_list
        reading = self.reading
        ram = enemy_list.ram(self.emulator)
        env_kind = enemy_list.env_kind_from_ram(ram)
        playing = (int(ram[0x721]) == 0x81) if env_kind == "fortress" else (reading.status == states.PLAYING)
        wraps = env_kind in ("w1", "w3")
        start_door = self.config["view"].get("start_door", "door")
        if env_kind in ("w1", "w3") and getattr(self, "blocks_stage", None) != reading.stage:
            self.blocks, self.blocks_stage = block_map.stage_blocks(self.emulator, start_door), reading.stage
            self.raw_blocks = block_map.stage_raw_blocks(self.emulator)
            self._room_blocks_cache = (None, None)
        before = getattr(self, "last_seen", None) or reading
        self.last_seen = reading
        ptr = int(ram[0x49]) | (int(ram[0x4A]) << 8)
        in_room = (env_kind in ("w1", "w3")) and (not getattr(self, "room", False)) and (0x77C5 <= ptr < 0x7FF0)
        raw_window = None
        if not playing:
            shown = np.zeros((len(block_map.LAYERS), block_map.MAP_ROWS, block_map.COLUMNS), np.uint8)
            obs_reading, obs_before = reading, before
        elif env_kind in ("w2", "fortress"):
            obs_reading = replace(reading, height=0) if env_kind == "fortress" else reading
            obs_before = replace(before, height=0) if env_kind == "fortress" else before
            shown, raw_window = block_map.live_base_and_raw(ram, obs_reading, env_kind, start_door=start_door)
        elif in_room:
            # Side room: decode active room layout from pointer 0x0049..0x004A with room-relative height=0,
            # matching GymEnv._reset_room() so trained side-room combat/exit skills transfer directly.
            cached_ptr, cached_blocks = getattr(self, "_room_blocks_cache", (None, None))
            if cached_ptr != ptr or cached_blocks is None:
                cached_blocks = block_map.room_blocks(self.emulator, ptr=ptr, door_open=True)
                self._room_blocks_cache = (ptr, cached_blocks)
            obs_reading = replace(reading, height=0)
            obs_before = replace(before, height=0)
            room_stood = np.zeros((block_map.MAP_ROWS, block_map.COLUMNS), bool)
            shown = block_map.layers(cached_blocks, room_stood, obs_reading)
        else:
            obs_reading, obs_before = reading, before
            shown = block_map.layers(self.blocks, self.stood, reading)
            if not getattr(self, "room", False):
                raw_blks = getattr(self, "raw_blocks", None)
                if raw_blks is None:
                    raw_blks = block_map.stage_raw_blocks(self.emulator)
                    self.raw_blocks = raw_blks
                raw_window = block_map.raw_window_vertical(raw_blks, reading)
        obs_version = self.config.get("view", {}).get("obs_version", 1)
        if obs_version >= 2:
            now = enemy_list.enemies(ram, wraps=wraps) if playing else {}
            prev = getattr(self, "enemies_before", None)
            arrs = enemy_list.arrows(ram, wraps=wraps) if playing else []
            in_any_room = in_room or bool(getattr(self, "room", False))
            if obs_version >= 5:
                if playing:
                    item = enemy_list.stage_item(ram, wraps=wraps)
                    if item is not None:
                        now = dict(now)
                        now[enemy_list.ITEM_BASE] = (enemy_list.HEART, item[1], item[2])
                tables = enemy_list.enemy_tables(self.emulator) if playing else (None, None)
                stats = enemy_list.enemy_combat_stats(ram, now, tables) if playing else {}
                mem_scalars, recent_dwell = self._update_v4_memory(obs_reading, playing, in_any_room, wraps=wraps)
                vel_prev = getattr(self, "enemy_vel_before", None)
                if env_kind == "w2":
                    goal_dx, goal_dy = 1.0, 0.0
                elif env_kind == "fortress":
                    goal_dx, goal_dy = block_map.fortress_goal_vector(self.emulator, ram) if playing else (0.0, 0.0)
                else:
                    goal_dx, goal_dy = 0.0, 1.0
                cursed = bool(int(ram[0x6F]) != 0) if playing else False
                seen = {
                    "map": block_map.layers_v5(
                        shown, now, prev, arrs, stats,
                        recent_dwell=recent_dwell if playing else None,
                        reading=obs_reading if playing else None,
                        raw_window=raw_window if playing else None,
                        wraps=wraps,
                    ),
                    "numbers": block_map.numbers_v5(
                        obs_reading, ram, full, in_room=in_any_room, memory_scalars=mem_scalars,
                        goal_dx=goal_dx, goal_dy=goal_dy, wraps=wraps, cursed=cursed,
                    ),
                    "entities": enemy_list.entities_v5(
                        now, prev, vel_before=vel_prev, combat_stats=stats,
                        env_kind=env_kind, in_room=in_any_room, wraps=wraps,
                    ),
                }
                self.enemy_vel_before = enemy_list.enemy_velocities(now, prev, wraps=wraps) if playing else None
            elif obs_version >= 4:
                if playing:
                    item = enemy_list.stage_item(ram)
                    if item is not None:
                        now = dict(now)
                        now[enemy_list.ITEM_BASE] = (enemy_list.HEART, item[1], item[2])
                tables = enemy_list.enemy_tables(self.emulator) if playing else (None, None)
                stats = enemy_list.enemy_combat_stats(ram, now, tables) if playing else {}
                mem_scalars, recent_dwell = self._update_v4_memory(obs_reading, playing, in_any_room)
                vel_prev = getattr(self, "enemy_vel_before", None)
                seen = {
                    "map": block_map.layers_v4(
                        shown, now, prev, arrs, stats,
                        recent_dwell=recent_dwell if playing else None,
                        reading=obs_reading if playing else None,
                    ),
                    "numbers": block_map.numbers_v4(obs_reading, ram, full, in_room=in_any_room, memory_scalars=mem_scalars),
                    "entities": enemy_list.entities_v4(now, prev, vel_before=vel_prev, combat_stats=stats),
                }
                self.enemy_vel_before = enemy_list.enemy_velocities(now, prev) if playing else None
            elif obs_version >= 3:
                if playing:
                    item = enemy_list.stage_item(ram)
                    if item is not None:
                        now = dict(now)
                        now[enemy_list.ITEM_BASE] = (enemy_list.HEART, item[1], item[2])
                tables = enemy_list.enemy_tables(self.emulator) if playing else (None, None)
                stats = enemy_list.enemy_combat_stats(ram, now, tables) if playing else {}
                seen = {
                    "map": block_map.layers_v3(shown, now, prev, arrs, stats),
                    "numbers": block_map.numbers_v2(obs_reading, ram, full, in_room=in_any_room),
                    "entities": enemy_list.entities_v3(now, prev, stats),
                }
            else:
                seen = {
                    "map": block_map.layers_v2(shown, now, prev, arrs),
                    "numbers": block_map.numbers_v2(obs_reading, ram, full, in_room=in_any_room),
                    "entities": enemy_list.entities_v2(now, prev),
                }
            self.enemies_before = now if playing else None
            return seen
        seen = {"map": shown, "numbers": block_map.numbers(obs_reading, obs_before, full)}
        if self.config["view"].get("enemies"):   # the enemies near him (enemy_list.py)
            now = enemy_list.enemies(ram) if playing else {}
            seen["enemies"] = enemy_list.numbers(now, getattr(self, "enemies_before", None), self.config["view"].get("enemy_kinds", 1))
            self.enemies_before = now if playing else None
        return seen

    def _update_v4_memory(self, obs_reading, playing, in_any_room, wraps=True):
        """Maintain stage-agnostic short-term temporal memory for obs_version 4+.

        Resets cleanly on new episodes (self.enemies_before is None) and clears spatial/height
        buffers on side-room entry/exit so main-stage and room coordinates never mix.
        """
        from experiments.train_screen import enemy_list
        fresh_episode = getattr(self, "enemies_before", None) is None
        if fresh_episode or not hasattr(self, "_v4_dwell"):
            self._v4_in_room = in_any_room
            self._v4_dwell = {}
            self._v4_pos_hist = deque(maxlen=16)
            self._v4_last_across = None
            self._v4_unwrapped_x = 0.0
            self._v4_best_up = None
            self._v4_steps_since_best = 0
            self._v4_prev_health = int(obs_reading.health)
            self._v4_steps_since_hit = 1000
            self._v4_act_ema = [0.0, 0.0, 0.0, 0.0]
            self.enemy_vel_before = None
        elif in_any_room != self._v4_in_room:
            self._v4_in_room = in_any_room
            self._v4_dwell = {}
            self._v4_pos_hist = deque(maxlen=16)
            self._v4_last_across = None
            self._v4_unwrapped_x = 0.0
            self._v4_best_up = None
            self._v4_steps_since_best = 0
            self.enemy_vel_before = None

        if playing:
            up, across = block_map.feet(obs_reading)
            col_cell = (across // block_map.BLOCK) % block_map.COLUMNS if wraps else (across // block_map.BLOCK)
            cell = (up // block_map.BLOCK, col_cell)
            decayed = {}
            for k, v in self._v4_dwell.items():
                nv = v * 0.94
                if nv >= 0.02:
                    decayed[k] = nv
            decayed[cell] = min(1.0, decayed.get(cell, 0.0) + 0.18)
            self._v4_dwell = decayed

            if self._v4_last_across is not None:
                self._v4_unwrapped_x += enemy_list._dx(across, self._v4_last_across, wraps=wraps)
            self._v4_last_across = across
            self._v4_pos_hist.append((up, self._v4_unwrapped_x))

            if self._v4_best_up is None or up > self._v4_best_up:
                self._v4_best_up = up
                self._v4_steps_since_best = 0
            else:
                self._v4_steps_since_best += 1

            hp = int(obs_reading.health)
            if hp < self._v4_prev_health:
                self._v4_steps_since_hit = 0
            else:
                self._v4_steps_since_hit = min(self._v4_steps_since_hit + 1, 1000)
            self._v4_prev_health = hp

            if not fresh_episode:
                held = getattr(self, "_last_held", ())
                ax = (1.0 if "RIGHT" in held else 0.0) - (1.0 if "LEFT" in held else 0.0)
                ay = (1.0 if "UP" in held else 0.0) - (1.0 if "DOWN" in held else 0.0)
                aj = 1.0 if "A" in held else 0.0
                ab = 1.0 if "B" in held else 0.0
                alpha = 0.35
                ema = self._v4_act_ema
                ema[0] = (1.0 - alpha) * ema[0] + alpha * ax
                ema[1] = (1.0 - alpha) * ema[1] + alpha * ay
                ema[2] = (1.0 - alpha) * ema[2] + alpha * aj
                ema[3] = (1.0 - alpha) * ema[3] + alpha * ab

        if self._v4_pos_hist:
            old_up, old_ux = self._v4_pos_hist[0]
            cur_up, cur_ux = self._v4_pos_hist[-1]
            recent_dy = float(np.clip((cur_up - old_up) / 48.0, -1.0, 1.0))
            recent_dx = float(np.clip((cur_ux - old_ux) / 64.0, -1.0, 1.0))
        else:
            recent_dy = 0.0
            recent_dx = 0.0
        stall_pressure = float(min(self._v4_steps_since_best, 150) / 75.0 - 1.0)
        recent_hit = float(2.0 * np.exp(-self._v4_steps_since_hit / 15.0) - 1.0)
        ema_x, ema_y, ema_j, ema_b = self._v4_act_ema
        scalars = [recent_dy, recent_dx, stall_pressure, recent_hit, ema_x, ema_y, ema_j * 2.0 - 1.0, ema_b * 2.0 - 1.0]
        return scalars, self._v4_dwell

    def _picture(self):
        """The current picture as the player is shown it: layers, then rows, then columns."""
        if self.config.get("view", {}).get("style") == "map":
            return None   # the map view sends no pictures
        frame, view = self.emulator.screen(), self.config.get("view", {"style": "plain"})
        if view["style"] in NEAR_AND_FAR:
            return NEAR_AND_FAR[view["style"]](frame, self.reading.x, self.reading.y)
        if view["style"] == "centred":
            return centred(frame, self.reading.x, self.reading.y, view["shrink"]).transpose(2, 0, 1)
        return shrink(frame)[None]

    def _separate_platform(self, across, up, reading):
        """Return whether Pit's current standing block belongs to an unvisited platform.

        It is the same platform if a block he has already stood in, at this level and within a few blocks to
        either side, is joined to this one by unbroken floor in the game's picture: no gap of background
        colour, a few pixels wide, in the rows just under his feet. Anything else is a new place to have landed.
        """
        size = self.config["reward"].get("block_pixels", 16)
        frame = self.emulator.screen()
        rows = frame[min(reading.y + 1, frame.shape[0] - 1):reading.y + 8].astype(int).sum(axis=2)
        floor = (rows > BACKGROUND_BRIGHTNESS).any(axis=0)  # True in each column where something is drawn under his feet
        here = (reading.x + 4) % FULL_WIDTH - HIDDEN_EDGE  # the column of the picture his middle is in
        for step in (-1, 1):
            for away in range(1, SAME_PLATFORM_BLOCKS + 1):
                other = across + step * away
                if not 0 <= other < self.stood.shape[1]:
                    break
                if self.stood[up, other]:
                    there = other * size + size // 2 - HIDDEN_EDGE
                    first, last = sorted((here, there))
                    first, last = max(first, 0), min(last, len(floor) - 1)
                    between = floor[first:last + 1]
                    gap = max((len(run) for run in "".join("x" if drawn else " " for drawn in between).split("x")), default=0)
                    if last >= first and gap < FLOOR_GAP_PIXELS:
                        return False
                    break
        return True

    def _items(self):
        """The item lying in the stage, if any (is it there, which kind, how far down the screen), and his hammers."""
        memory = self.emulator.memory()
        return tuple(states._byte(memory, address) for address in (ITEM_THERE, ITEM_KIND, ITEM_DOWN, HAMMERS))

    @staticmethod
    def altitude(reading):
        """How high the player himself is: the height the view has climbed, plus where he stands on screen."""
        return reading.height + SCREEN - reading.y

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        starts = self.config["starts"]
        from_bank = bool(self.bank) and self.np_random.random() >= starts["stage_start_share"]
        if from_bank and self.practice and self.np_random.random() < starts["practice_share"]:
            self.emulator.load(self.bank[self.practice[self.np_random.integers(len(self.practice))]])
        else:
            self.emulator.load(self.bank[self.np_random.integers(len(self.bank))] if from_bank else self.start)
        if from_bank and self.np_random.random() < starts["random_health_share"]:
            # a practice drill (D-011): begin with any amount of health
            health = int(self.np_random.integers(1, self.config["reward"]["full_health"] + 1))
            self.emulator._data.memory.assign(constant("address_health"), "|u1", health)
        self.emulator.step((), 1)  # the screen is only redrawn when the game moves on; without this the first picture is stale
        return self._begin(), {}

    def _begin(self):
        """Start an attempt from wherever the game now is."""
        self.reading = states.read(self.emulator)
        picture = self._picture()
        self.pictures.extend([picture] * self.pictures.maxlen)
        mem = self.emulator.memory()
        m0, m4 = mem[0], mem[0x400]
        self.first_a0 = int(m0[0xA0])
        self.mode = getattr(self, "stage_mode", "vertical")
        self.best = self.first = self.reading.height  # how far the view has climbed; kept for the record
        if self.mode == "horizontal":
            hx = (int(m4[0xD1]) - 1) * 256 + int(m0[0xFE]) + int(self.reading.x)
            self.best_altitude = self.first_altitude = hx
        elif self.mode == "fortress":
            self.visited_rooms = {int(m0[0x46])}
            self.best_altitude = self.first_altitude = 0
            self._fortress_playing_before = (int(m4[0x321]) == 0x81)
        else:
            self.best_altitude = self.first_altitude = self.altitude(self.reading)  # how high the player himself has been; what is paid for
        self.away_from = None  # the height he left the stage at, while he is through a doorway
        # Where he has stood this attempt, by block: rows up the stage, columns across it.
        # The block he begins in is marked and never paid for.
        self.stood = np.zeros((MOST_BLOCK_ROWS, FULL_WIDTH // self.config["reward"].get("block_pixels", 16)), bool)
        across, up = self._block(self.reading)
        if 0 <= up < MOST_BLOCK_ROWS:
            self.stood[up, across] = True
        self.new_blocks = self.harps = self.hammers = self.hits = self.drops = self.platforms = 0
        self.items = self._items()
        self.altitude_before = None  # his height one step before the last reading; used to tell standing from the air
        self.first_stage = self.reading.stage
        self.steps = self.since_progress = 0
        self._last_held = ()
        self.blocks_stage = self.raw_blocks = self.last_seen = self.enemies_before = None   # the map view reads the stage's blocks again
        return self._observe()

    def step(self, action):
        pay, before, altitude_before = self.config["reward"], self.reading, self.altitude_before
        self.altitude_before = self.altitude(before)
        held = self.held(action)
        self._last_held = held
        mode = getattr(self, "mode", "vertical")
        # Thin-floor crouch-drop detection: look ahead with vs without DOWN held to check if crouch caused sinking.
        crouch_drops_him = False
        if (mode == "vertical" and "DOWN" in held and pay.get("dropped_through_floor", 0.0) and before.status == states.PLAYING
                and altitude_before == self.altitude(before)):
            saved, frames = self.emulator.save(), self.config["frames_per_step"]
            without = tuple(button for button in held if button != "DOWN")
            self.plain_step(held, frames)
            self.plain_step(without, 2 * frames)
            sinks = self.altitude(states.read(self.emulator)) < self.altitude(before)
            self.emulator.load(saved)
            if sinks:
                self.plain_step(without, 3 * frames)
                crouch_drops_him = not self.altitude(states.read(self.emulator)) < self.altitude(before)
                self.emulator.load(saved)
        self.emulator.step(held, self.config["frames_per_step"])
        reading = self.reading = states.read(self.emulator)
        mem = self.emulator.memory()
        mem0, mem4 = mem[0], mem[0x400]
        raw_status = int(mem4[0x321])
        cur_a0 = int(mem0[0xA0])
        items_before, self.items = self.items, self._items()
        self.pictures.append(self._picture())
        self.steps += 1
        self.since_progress += 1
        reward = pay.get("per_choice_with_crouch", 0.0) if "DOWN" in held else 0.0  # optional crouch penalty
        if mode == "fortress":
            playing_now = (raw_status == 0x81)
            died = getattr(self, "_fortress_playing_before", False) and raw_status in (0xC0, 0x00)
            cleared = (cur_a0 > getattr(self, "first_a0", cur_a0))
            self._fortress_playing_before = playing_now
        else:
            playing_now = (reading.status == states.PLAYING)
            died = states.died(before, reading)
            cleared = states.cleared(before, reading) or (
                getattr(self, "first_stage", 0) == 2 and (cur_a0 == getattr(self, "first_a0", 2) + 1 or int(mem0[0x3A]) >= 0x10)
            )
        if cleared:
            health = min(max(before.health, 1), pay["full_health"])
            reward += pay["stage_cleared"] * (1 + (health - 1) / (pay["full_health"] - 1))
        elif died:
            reward += pay["death"]
        elif playing_now:
            if mode == "fortress":
                room_id = int(mem0[0x46])
                if room_id not in self.visited_rooms:
                    self.visited_rooms.add(room_id)
                    self.best_altitude = (len(self.visited_rooms) - 1) * SCREEN
                    self.since_progress = 0
            elif mode == "horizontal":
                in_side_room = int(mem0[0x4A]) < 0xB0
                if in_side_room and self.away_from is None:
                    self.away_from = self.best_altitude
                elif not in_side_room and self.away_from is not None:
                    self.away_from = None
                if before.status == states.PLAYING and self.away_from is None:
                    hx = (int(mem4[0xD1]) - 1) * 256 + int(mem0[0xFE]) + int(reading.x)
                    if hx > self.best_altitude and hx - self.best_altitude <= 64:
                        reward += pay["per_pixel_of_new_height"] * (hx - self.best_altitude)
                        self.best_altitude = hx
                        self.since_progress = 0
            else:
                ptr = int(mem0[0x49]) | (int(mem0[0x4A]) << 8)
                in_side_room = 0x77C5 <= ptr < 0x7FF0
                if in_side_room and self.away_from is None:
                    self.away_from = before.height
                elif not in_side_room and self.away_from is not None:
                    self.away_from = None
                jumped = abs(reading.height - before.height) > pay["largest_real_height_step"]
                if before.status == states.PLAYING and not jumped and self.away_from is None:
                    self.best = max(self.best, reading.height)
                    if self.altitude(reading) > self.best_altitude:
                        reward += pay["per_pixel_of_new_height"] * (self.altitude(reading) - self.best_altitude)
                        self.best_altitude = self.altitude(reading)
                        self.since_progress = 0
                    # Exploration bonus for standing in a new block (constant height over 2 steps).
                    if self.altitude(reading) == self.altitude(before) == altitude_before:
                        across, up = self._block(reading)
                        if 0 <= up < MOST_BLOCK_ROWS and not self.stood[up, across]:
                            # A new platform pays more, unless it is well below the highest he has been:
                            # dropping down to collect platforms must not pay.
                            if (pay.get("per_new_platform", 0.0)
                                    and self.altitude(reading) >= self.best_altitude - pay.get("new_platform_reach", 24)
                                    and self._separate_platform(across, up, reading)):
                                self.platforms += 1
                                reward += pay["per_new_platform"]
                            self.stood[up, across] = True
                            self.new_blocks += 1
                            reward += pay.get("per_new_block_stood_on", 0.0)
            # Harp collection detection (cleared while still onscreen, not scrolled off bottom).
            there, kind, down, hammers = items_before
            if (there == ITEM_IS_THERE and kind == HARP and down < ITEM_LEAVES_SCREEN_AT
                    and self.items[0] != ITEM_IS_THERE):
                self.harps += 1
                reward += pay.get("harp_touched", 0.0)
            if 0 < self.items[3] - hammers <= 4:
                self.hammers += self.items[3] - hammers
                reward += pay.get("per_hammer_collected", 0.0) * (self.items[3] - hammers)
            if crouch_drops_him:
                self.drops += 1
                reward += pay["dropped_through_floor"]
            change = reading.health - before.health
            if 0 < change <= pay["full_health"]:
                reward += pay["per_health_point_gained"] * change
            elif -pay["full_health"] <= change < 0:
                reward += pay["per_health_point_lost"] * -change
                self.hits += 1
        stopped = not (died or cleared) and (self.since_progress >= self.config["stall_step_limit"]
                                             or self.steps >= self.config["episode_step_limit"])
        stalled = stopped and self.since_progress >= self.config["stall_step_limit"]
        if stalled:
            reward += pay.get("cut_off", 0.0)  # for being cut off after making no progress
        info = {}
        if died or cleared or stopped:
            if mode == "horizontal":
                ended_at = int(self.best_altitude - self.first_altitude)
            elif mode == "fortress":
                ended_at = int(self.best_altitude)
            else:
                ended_at = self.altitude(before) - START_ALTITUDE
            summary = {"climbed": self.best - self.first, "died": died, "cleared": cleared,
                       "stage": self.first_stage, "steps": self.steps,
                       "player_climbed": self.best_altitude - self.first_altitude,
                       "new_blocks": self.new_blocks,
                       "harps": self.harps, "hammers": self.hammers, "drops": self.drops,
                       "platforms": self.platforms,
                       # a fall leaves health as it was; death by enemies brings it to 0
                       "fell": died and reading.health > 0, "stalled": stalled,
                       "hits": self.hits + (died and reading.health == 0 and before.health > 0),
                       "ended_at": ended_at,
                       "health_at_end": before.health}
            if mode == "fortress":
                summary["unique_rooms"] = len(getattr(self, "visited_rooms", ()))
                summary["eggplant_cursed"] = bool(int(mem0[0x6F]) != 0)
            info["episode_summary"] = summary
        return self._observe(), reward, died or cleared, stopped, info

    def close(self):
        self.emulator.close()
