"""The gym as a training environment: every attempt is at a made-up level (D-026).

Each attempt it picks a kind of level, a proven level of that kind, and a
start; writes the level over stage 1 before the game draws it; and ends the
attempt at the exit door, at a death, or at a time limit. What he is paid is
in pay.py. Crouch is on: all 36 button choices go to the game as they are.

He is shown what the players of experiments 006 to 014 were shown (the "two"
view of experiments/train_screen/env.py, with the "been here" layer, D-020),
or the "wide" view from experiment 017 on: the near view covers four times
the area at half detail, or "wide-full" from
experiment 018 on: the same area at full detail, four times the dots. The
older views are kept as they were, so older players still play.

A level comes from a pool: a folder of KIND.jsonl files written by
pool.py, each line a seed, a fingerprint of the layout and the buttons
that beat it. A line whose fingerprint is not what the maker makes for that
seed has no proof, and the environment refuses it (D-027).

A part-way start is made by playing the proof's
own buttons until Pit stands on a later floor. The proof is used for nothing
else: the player never sees it.
"""

import json
from collections import deque
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np

from experiments.fake_levels import gym_maker, gym_prove, level as levels, nose_room
from experiments.fake_levels.generate import standing_altitude
from experiments.train_gym.pool import POOLS, pool_names
from experiments.train_gym.pay import CLEARED, ENDS, Pay, platform_under
from experiments.train_screen.env import (CLEAN_ACTIONS, CLEAN_ACTIONS_V2, FAR_COLUMNS, FAR_ROWS, FULL_CHOICES, FULL_WIDTH, MOST_BLOCK_ROWS,
                                          NEAR_AND_FAR, NEAR_SHAPES, ScreenEnv, map_spaces)
from src import state as states
from src.emulator import Emulator

LEAD_IN = levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES   # frames from the layout arriving to the player having control
FRAMES_A_SECOND = 60
HEART_COUNT = 0x14A   # the hearts Pit holds (log run 118)
WORLD_SCREENS = 47            # the four enemy tables' entries for the first world's screens; 47 to 52 are not screens
NO_ENEMY_SOURCES = (7, 9, 16)  # screens whose bytes gave no enemies at all in 900 frames (log run 100)


def pool_of(setting, kind):
    """Which of the pools a `pool` setting names holds this kind: the first that has it, or None."""
    return next((name for name in pool_names(setting) if (POOLS / name / f"{kind}.jsonl").exists()), None)


def read_pool(name, kinds):
    """The proven levels of each kind in the pool of this name, or in the pools "a+b" names: {kind: [line, ...]}, each
    line as pool.py wrote it. Each kind comes from the first pool that has it."""
    pool = {}
    for kind in kinds:
        folder = POOLS / (pool_of(name, kind) or pool_names(name)[0])
        path = Path(folder) / f"{kind}.jsonl"
        if not path.exists():
            raise SystemExit(f"no proven levels of kind '{kind}' in {folder}")
        pool[kind] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not pool[kind]:
            raise SystemExit(f"no proven levels of kind '{kind}' in {folder}")
    return pool


def proven_level(line):
    """The level a pool line is the proof of. Refuses a line whose layout is not what the maker now makes."""
    level = gym_maker.make_level(line["kind"], line["seed"])
    if gym_prove.fingerprint(level) != line["layout"]:
        raise ValueError(f"{line['kind']} seed {line['seed']}: the proof is of a different layout; this level has no proof")
    return level


def frames_of(line):
    """The proof's buttons, one entry for each frame from the moment the layout arrives."""
    return [tuple(buttons) for buttons, frames in line["pressed"] for _ in range(frames)]


def arrivals(step, read, level, line, settings, every):
    """Play the proof on from the end of the lead-in. Each time a choice's worth of frames brings Pit onto a later
    floor, give (that floor, the frame), with the game left at that moment. Stops at the door or the proof's end.

    `step` and `read` are the game's: step(buttons) plays one frame, read() gives its state. The environment's slow
    way of making a part-way start and ready.py's ready-made starts both come from here, so they are the same.
    """
    pressed = frames_of(line)
    follow = Pay(level, settings, read())
    frame = LEAD_IN
    while frame < len(pressed) and follow.ended is None:
        before = follow.reached
        for buttons in pressed[frame:frame + every]:
            step(buttons)
        frame += every
        follow.after(read())
        if follow.reached > before and follow.ended is None:
            yield follow.reached, frame


class ReadyStarts:
    """Starts worked out in advance by ready.py: for each level, the game at the end of the lead-in less one frame,
    and at each later floor the proof reaches. Kept in files beside the pool and read from them as wanted."""

    def __init__(self, folder):
        import mmap
        self.folder, self.index, self.files, self.mmap = Path(folder), json.loads((Path(folder) / "index.json").read_text()), {}, mmap

    def snapshot(self, place):
        name, offset, length = place
        if name not in self.files:
            with open(self.folder / name, "rb") as file:
                self.files[name] = self.mmap.mmap(file.fileno(), 0, access=self.mmap.ACCESS_READ)
        return bytes(self.files[name][offset:offset + length])

    def of(self, line):
        return self.index.get(f"{line['kind']}/{line['seed']}")


class GymEnv(ScreenEnv):
    def __init__(self, config):
        gym.Env.__init__(self)
        if (config["view"]["style"] not in NEAR_AND_FAR and config["view"]["style"] != "map") or config["buttons"] not in ("full", "clean", "clean_v2"):
            raise SystemExit(f"the gym is built for the views {', '.join(NEAR_AND_FAR)} and map, and buttons 'full', 'clean', or 'clean_v2'")
        self.config = config
        self.emulator = Emulator()
        self.plain_step = self.emulator.step  # kept apart: the video recorders wrap emulator.step to film every frame
        levels.to_layout(self.emulator)
        self.layout = self.emulator.save()
        self.kinds = [kind for kind, share in config["kinds"].items() if share > 0]
        shares = np.array([config["kinds"][kind] for kind in self.kinds], float)
        self.shares = shares / shares.sum()
        self.pool = read_pool(config["pool"], self.kinds)
        self.ready_of = {}   # for each kind, the ready-made starts of the pool it comes from, if that pool has them
        readies = {}
        for kind in self.kinds:
            name = pool_of(config["pool"], kind)
            ready = POOLS / name / "ready"
            if name not in readies:
                readies[name] = (ReadyStarts(ready) if config["starts"].get("ready_made", True)
                                 and (ready / "index.json").exists() else None)
            self.ready_of[kind] = readies[name]
        self.made = {}   # the levels made so far in this process, so each is made once
        self.emulator.load(self.layout)   # the first world's enemy bytes, as the game holds them (log run 100)
        self.world_enemies = [levels._peek(self.emulator, address, WORLD_SCREENS) for address in levels.ENEMY_TABLES]
        self.layout_w3 = None
        self.world3_enemies = None
        if float(config.get("world3", {}).get("share", 0.0)) > 0.0:
            # Capture World 3 (Skyworld) Cart RAM layout snapshot + 41-screen Skyworld enemy tables once per worker.
            self.emulator.close()
            self.emulator = Emulator()
            self.plain_step = self.emulator.step
            levels.to_layout_w3(self.emulator)
            self.layout_w3 = self.emulator.save()
            self.world3_enemies = [levels._peek(self.emulator, addr, levels.W3_WORLD_SCREENS) for addr in levels.W3_ENEMY_TABLES]
            self.emulator.load(self.layout)
        self.map_view = config["view"]["style"] == "map"
        self.buttons_mode = config["buttons"]
        self.two, self.full_buttons = not self.map_view, (self.buttons_mode == "full")
        self.sticky_action_prob = float(config.get("sticky_action_prob", 0.0))
        self._last_action = None
        seen = config["frames_seen"]
        self.pictures = deque(maxlen=seen)
        self.observation_space = gym.spaces.Dict(map_spaces(config["view"])) if self.map_view else gym.spaces.Dict({
            "near": gym.spaces.Box(0, 255, (seen * 3, *NEAR_SHAPES[config["view"]["style"]]), np.uint8),
            "far": gym.spaces.Box(0, 255, (seen + 1, FAR_ROWS, FAR_COLUMNS), np.uint8),  # the last layer is "been here"
            "numbers": gym.spaces.Box(0.0, 1.0, (2,), np.float32)})
        if self.buttons_mode == "clean_v2":
            self.action_space = gym.spaces.Discrete(len(CLEAN_ACTIONS_V2))
        elif self.buttons_mode == "clean":
            self.action_space = gym.spaces.Discrete(len(CLEAN_ACTIONS))
        else:
            self.action_space = gym.spaces.MultiDiscrete(FULL_CHOICES)
        self.wave_mode = False
        self._wave_env = None
        self._wave_pool = []
        self._wave_weights = None
        if float(config.get("wave", {}).get("share", 0.0)) > 0.0:
            self._validate_wave_config()

    def _validate_wave_config(self):
        obs_v = int(self.config["view"].get("obs_version", 1))
        if not (self.map_view and obs_v == 5 and self.buttons_mode == "clean_v2"):
            raise ValueError(
                f"wave arena requires view.style='map', view.obs_version=5, buttons='clean_v2' "
                f"(got style={self.config['view']['style']!r}, obs_version={obs_v}, buttons={self.buttons_mode!r})"
            )

    def _ensure_wave_env(self):
        if self._wave_env is not None:
            return self._wave_env
        self._validate_wave_config()
        from experiments.wave_arena.env import WaveArenaEnv
        from experiments.wave_arena.train_waves import DEFAULT_WAVE_WEIGHTS
        from experiments.wave_arena.waves import WAVES

        wcfg = self.config.get("wave", {})
        waves = [int(w) for w in wcfg.get("waves", [])] or list(range(1, len(WAVES) + 1))
        raw_weights = wcfg.get("weights", [])
        if raw_weights:
            if len(raw_weights) != len(waves):
                raise ValueError(f"wave.weights length ({len(raw_weights)}) must match wave.waves ({len(waves)})")
            weights = np.asarray(raw_weights, dtype=np.float64)
        elif waves == list(range(1, len(WAVES) + 1)):
            weights = np.asarray(DEFAULT_WAVE_WEIGHTS, dtype=np.float64)
        else:
            weights = np.ones(len(waves), dtype=np.float64)
        self._wave_pool = waves
        self._wave_weights = weights / weights.sum()
        self._wave_env = WaveArenaEnv(
            start_wave=waves[0],
            single_wave=True,
            wave_pool=waves,
            wave_weights=self._wave_weights.tolist(),
            frames_per_step=int(self.config["frames_per_step"]),
            max_steps=int(wcfg.get("max_steps", 450)),
            intro_frames=0,
            hit_frames=0,
            clear_frames=0,
            end_on_hit=bool(wcfg.get("end_on_hit", True)),
            in_room_flag=bool(wcfg.get("in_room_flag", False)),
            emulator=self.emulator,
        )
        self.emulator = self._wave_env.arena.emulator
        self.plain_step = self.emulator.step
        return self._wave_env

    def _wave_mode(self, options):
        """Return whether this episode runs in the structured 14-wave combat arena.

        With wave.share == 0.0 and no explicit wave option, no random number is drawn so older runs are unchanged.
        """
        if "wave" in options:
            return bool(options["wave"])
        if "wave_num" in options:
            return True
        share = float(self.config.get("wave", {}).get("share", 0.0))
        return share > 0.0 and bool(self.np_random.random() < share)

    def _reset_wave(self, options):
        wenv = self._ensure_wave_env()
        if "wave_num" in options:
            wave_num = int(options["wave_num"])
        elif isinstance(options.get("wave"), int) and not isinstance(options.get("wave"), bool):
            wave_num = int(options["wave"])
        else:
            idx = int(self.np_random.choice(len(self._wave_pool), p=self._wave_weights))
            wave_num = int(self._wave_pool[idx])
        self._wave_num = wave_num
        self.room = False
        self.real = False
        self.battle = False
        self.world3 = False
        self.steps = 0
        wenv.arena.emulator = self.emulator
        obs, _ = wenv.reset(options={"wave": wave_num})
        self.emulator = wenv.arena.emulator
        self.plain_step = self.emulator.step
        return obs, {}

    def _step_wave(self, action):
        wenv = self._wave_env
        obs, reward, terminated, truncated, winfo = wenv.step(int(action))
        self.steps = wenv.steps
        scale = float(self.config.get("wave", {}).get("reward_scale", 1.0))
        reward = float(reward) * scale
        info = {}
        if terminated or truncated:
            ev = winfo.get("events")
            cleared = bool(ev is not None and ev.wave_cleared)
            hit = bool(ev is not None and ev.hit)
            ended = CLEARED if cleared else ("hit" if hit else "time")
            kills = int(winfo.get("wave_kills", 0))
            target = int(winfo.get("wave_target", 1))
            info["episode_summary"] = {
                "kind": "wave-arena",
                "seed": int(self._wave_num),
                "ended": ended,
                "began_at": 0,
                "reached": kills,
                "floors": target,
                "health_lost": 1 if hit else 0,
                "steps": self.steps,
                "fell_back": False,
                "enemies": 1,
                "kills": kills,
                "battle": 4,
                "hearts": 0,
            }
        return obs, reward, terminated, truncated, info

    def close(self):
        if getattr(self, "_wave_env", None) is not None:
            if self._wave_env.arena.emulator is self.emulator:
                self._wave_env.arena.emulator = None
            self._wave_env.close()
            self._wave_env = None
        super().close()

    def reset(self, *, seed=None, options=None):
        """Begin an attempt. options may fix the "kind", the "seed" and the "start" (a place in the level's list of floors)."""
        gym.Env.reset(self, seed=seed)
        options = options or {}
        self._last_action = None
        self._last_held = ()
        self.wave_mode = self._wave_mode(options)
        if self.wave_mode:
            return self._reset_wave(options)
        self.room = self._nose_room(options)
        if self.room:
            return self._reset_room()
        self.real = self._real_stage(options)
        if self.real:
            return self._reset_real(options)
        self.battle = self._battle(options)
        w3_share = float(self.config.get("world3", {}).get("share", 0.0))
        if "world3" in options:
            self.world3 = bool(options["world3"])
        else:
            self.world3 = (not self.battle) and w3_share > 0.0 and bool(self.np_random.random() < w3_share)
        battle = self.config.get("battle", {})
        if self.battle and not options.get("kind"):
            arenas = [kind for kind in battle["kinds"] if kind in self.pool]
            kind = arenas[self.np_random.integers(len(arenas))]
        else:
            kind = options.get("kind") or self.kinds[self.np_random.choice(len(self.kinds), p=self.shares)]
        if self.world3 and "world3" not in options and w3_share < 1.0 and kind in ("thin-floors", "everything"):
            # Keep 1x1 thin-floor crouch-drop levels in World 1 during mixed training so World 3's 1x1 solid translation never alters drop physics.
            self.world3 = False
        lines = self.pool[kind]
        if "seed" in options:
            line = next(line for line in lines if line["seed"] == options["seed"])
        else:
            line = lines[self.np_random.integers(len(lines))]
        key = (line["kind"], line["seed"])
        if key not in self.made:
            self.made[key] = proven_level(line)
        level = self.made[key]
        if self.world3:
            start = 0
        else:
            start = options.get("start")
            if start is None:
                later = range(1, len(level.floors) - 1)   # not the first floor, and not the one the door stands on
                part_way = len(later) > 0 and self.np_random.random() >= self.config["starts"]["true_start_share"]
                start = int(self.np_random.choice(later)) if part_way else 0
        reached, frame = self._put_him_at(level, line, start)
        self._enemies(level, dict(options, enemies=True) if self.battle else options)
        if start and not reached:
            self.fell_back = True   # the part-way start could not be had; he begins at the true start
        else:
            self.fell_back = False
        self.level, self.line = level, line
        self.reading = states.read(self.emulator)
        picture = self._picture()
        self.pictures.extend([picture] * self.pictures.maxlen)
        self.away_from = None   # gym levels have no doors to side rooms; the view's code asks for this
        self.stood = np.zeros((MOST_BLOCK_ROWS, FULL_WIDTH // self.config["reward"]["block_pixels"]), bool)
        self._mark_block()
        self.pay = Pay(level, self.pay_settings(), self.reading, reached)
        self.blocks_stage = self.raw_blocks = self.last_seen = self.enemies_before = None   # the map view reads this level's blocks afresh
        self.decoy_doors = []
        self._decoy_hit = set()
        self.pending_pickup = None
        self.pickups_collected = 0
        self._item_before = (0, 248)
        if self.map_view and not self.battle:
            self._place_decoy_doors(level, reached)
        if not self.battle and self.enemies_on:
            self._schedule_pickup(level, reached)
        limit = self.config["time_limit"]
        frames_left = max(limit["times_proof"] * (line["frames"] - frame), limit["least_seconds"] * FRAMES_A_SECOND)
        if self.battle:
            frames_left = battle["seconds"] * FRAMES_A_SECOND
        self.step_limit = frames_left // self.config["frames_per_step"]
        self.steps = 0
        return self._observe(), {}

    def pay_settings(self):
        """What this attempt pays: the reward settings, or in a battle kills (no cap) and hits only (log run 116)."""
        settings = self.config["reward"]
        if self.battle:
            settings = dict(settings, per_platform=0.0, door=0.0, door_hp_bonus=0.0,
                            door_no_hit_bonus=0.0,
                            per_kill=self.config["battle"]["per_kill"], kills_paid_per_floor=10 ** 6)
        elif not getattr(self, "enemies_on", False) and settings.get("door_no_hit_bonus", 0.0):
            settings = dict(settings, door_no_hit_bonus=0.0)
        return settings

    def _battle(self, options):
        """Return whether this episode is a battle arena drill.

        In the share `battle.share` of attempts (or as options["battle"] says), the attempt is a battle: a walled
        level of one of `battle.kinds`, enemies always on, from the busiest of the first world's enemy settings
        (`battle.sources`), a fixed time, pay for each kill and the usual cost for each hit, nothing for floors or
        the door. With the share at 0 no random number is drawn for it, so older runs are not changed."""
        share = self.config.get("battle", {}).get("share", 0.0)
        if "battle" in options:
            return bool(options["battle"])
        return share > 0 and bool(self.np_random.random() < share)

    def _enemies(self, level, options):
        """Enable or disable game enemies for this attempt.

        In the share of attempts the setting `enemies.share` gives (or as options["enemies"] says), each of the
        level's screens gets the enemy bytes of a screen of the first world chosen at random with this attempt's
        random numbers, so the same level meets different enemies from one attempt to the next (D-033). They are
        written into the four enemy tables after the start is loaded, which gives the same enemies as writing
        them in before play begins (log run 100). Proofs are made with enemies off (D-037)."""
        share = self.config.get("enemies", {}).get("share", 0.0)
        on = options["enemies"] if "enemies" in options else (share > 0 and self.np_random.random() < share)
        self.enemies_on, self.kills = bool(on), 0
        self.score_before = self._score()
        self.hearts, self.hearts_before = 0, self._heart_count()
        if not on:
            return
        en_cfg = self.config.get("enemies", {})
        if getattr(self, "world3", False) and self.world3_enemies is not None:
            w3_t = self.world3_enemies
            w3_sources = [s for s in range(levels.W3_WORLD_SCREENS) if any(tbl[s] for tbl in w3_t)]
            swarm_share = float(en_cfg.get("swarm_share", 0.0))
            if swarm_share > 0.0 and self.np_random.random() < swarm_share:
                slot_a = [(w3_t[0][s], w3_t[1][s]) for s in range(levels.W3_WORLD_SCREENS) if w3_t[0][s]]
                slot_b = [(w3_t[2][s], w3_t[3][s]) for s in range(levels.W3_WORLD_SCREENS) if w3_t[2][s]]
                rows = [[], [], [], []]
                for _ in range(level.screens):
                    a0, a1 = slot_a[int(self.np_random.integers(len(slot_a)))]
                    b0, b1 = slot_b[int(self.np_random.integers(len(slot_b)))]
                    rows[0].append(a0); rows[1].append(a1); rows[2].append(b0); rows[3].append(b1)
            else:
                chosen = [int(self.np_random.choice(w3_sources)) for _ in range(level.screens)]
                rows = [[tbl[s] for s in chosen] for tbl in w3_t]
            for address, values in zip(levels.W3_ENEMY_TABLES, rows):
                levels._poke(self.emulator, address, values + [0] * (levels.W3_STAGE_LIST_ROOM - level.screens))
        else:
            if en_cfg.get("all_underworld_sources", False):
                # Sample across all 46 valid Underworld screens spanning 1-1 (0..11), 1-2 (12..25), and 1-3 (26..45),
                # including Reaper/Blue-Flier/Nettler/Mcgoo waves that NO_ENEMY_SOURCES excluded on flat probes.
                sources = [screen for screen in range(46) if any(table[screen] for table in self.world_enemies)]
            else:
                sources = [screen for screen in range(WORLD_SCREENS) if screen not in NO_ENEMY_SOURCES
                           and any(table[screen] for table in self.world_enemies)]
            if getattr(self, "battle", False):
                sources = list(self.config["battle"]["sources"])
                chosen = [int(self.np_random.choice(sources)) for _ in range(level.screens)]
                rows = [[table[screen] for screen in chosen] for table in self.world_enemies]
            else:
                swarm_share = float(en_cfg.get("swarm_share", 0.0))
                if swarm_share > 0.0 and self.np_random.random() < swarm_share:
                    # Dual-slot swarm synthesis: pair an active Slot-A spawner (tables 0-1) with an active
                    # Slot-B spawner (tables 2-3) from world-1 enemy tables on every screen (~2x density).
                    # Biased by swarm_focus_share toward the high-attrition pairs:
                    #   Flier(8/10)+Snake(2), Reaper(13)+Flier(8/10), Reaper(13)+Snake(2), Flier(10)+Mcgoo(3).
                    t0, t1, t2, t3 = self.world_enemies
                    n_scr = 46 if en_cfg.get("all_underworld_sources", False) else WORLD_SCREENS
                    slot_a = [(t0[s], t1[s]) for s in range(n_scr) if t0[s]]
                    slot_b = [(t2[s], t3[s]) for s in range(n_scr) if t2[s]]
                    flier_a = [(t0[s], t1[s]) for s in range(n_scr) if t0[s] in (8, 10)]
                    reaper_a = [(t0[s], t1[s]) for s in range(n_scr) if t0[s] == 13]
                    snake_b = [(t2[s], t3[s]) for s in range(n_scr) if t2[s] == 2]
                    reaper_b = [(t2[s], t3[s]) for s in range(n_scr) if t2[s] == 13]
                    focus_pairs = [
                        (a, b) for a, b in (
                            (flier_a, snake_b),
                            (flier_a, reaper_b),
                            (reaper_a, snake_b),
                        ) if a and b
                    ]
                    focus_share = float(en_cfg.get("swarm_focus_share", 0.75))
                    rows = [[], [], [], []]
                    for _ in range(level.screens):
                        if focus_pairs and self.np_random.random() < focus_share:
                            pool_a, pool_b = focus_pairs[int(self.np_random.integers(len(focus_pairs)))]
                        else:
                            pool_a, pool_b = slot_a, slot_b
                        a0, a1 = pool_a[int(self.np_random.integers(len(pool_a)))]
                        b0, b1 = pool_b[int(self.np_random.integers(len(pool_b)))]
                        rows[0].append(a0)
                        rows[1].append(a1)
                        rows[2].append(b0)
                        rows[3].append(b1)
                else:
                    heavy_share = float(en_cfg.get("heavy_share", 0.0))
                    if heavy_share > 0.0:
                        heavy_sources = list(en_cfg.get("heavy_sources")
                                             or self.config.get("battle", {}).get("sources", sources))
                        chosen = [
                            int(self.np_random.choice(heavy_sources if self.np_random.random() < heavy_share else sources))
                            for _ in range(level.screens)
                        ]
                    else:
                        chosen = [int(self.np_random.choice(sources)) for _ in range(level.screens)]
                    rows = [[table[screen] for screen in chosen] for table in self.world_enemies]
            for address, values in zip(levels.ENEMY_TABLES, rows):
                levels._poke(self.emulator, address, values + [0] * (levels.STAGE_LIST_ROOM - level.screens))
        full = self.config["reward"]["full_health"]
        if not getattr(self, "battle", False):
            full_hp_share = float(en_cfg.get("full_hp_share", 0.0))
            if full_hp_share > 0.0 and self.np_random.random() < full_hp_share:
                # Keep real-stage starting HP (5..7, weighted toward full HP 7) in-distribution alongside low-HP drills.
                hi_choices = [max(1, full - 2), max(1, full - 1), full, full]
                health = int(hi_choices[int(self.np_random.integers(len(hi_choices)))])
                self.emulator._data.memory.assign(states.constant("address_health"), "|u1", health)
            else:
                short_range = en_cfg.get("short_climb_health_range") or []
                short_max_screens = int(en_cfg.get("short_climb_max_screens", 2))
                long_range = en_cfg.get("long_climb_health_range") or []
                if len(short_range) == 2 and level.screens <= short_max_screens:
                    lo = max(1, min(int(short_range[0]), full))
                    hi = max(lo, min(int(short_range[1]), full))
                    health = int(self.np_random.integers(lo, hi + 1))
                    self.emulator._data.memory.assign(states.constant("address_health"), "|u1", health)
                elif len(long_range) == 2:
                    lo = max(1, min(int(long_range[0]), full))
                    hi = max(lo, min(int(long_range[1]), full))
                    health = int(self.np_random.integers(lo, hi + 1))
                    self.emulator._data.memory.assign(states.constant("address_health"), "|u1", health)
                else:
                    lowest = int(en_cfg.get("lowest_health", full))
                    if lowest < full:
                        lowest = max(1, min(lowest, full))
                        health = int(self.np_random.integers(lowest, full + 1))
                        self.emulator._data.memory.assign(states.constant("address_health"), "|u1", health)

    def _place_decoy_doors(self, level, reached):
        """Optionally place 1..max_count non-exit decoy doors in the map view on mid-stage floors.

        With decoy_doors.share at 0 no random number is drawn, preserving older runs.
        """
        decoy_cfg = self.config.get("decoy_doors", {})
        share = float(decoy_cfg.get("share", 0.0))
        if share <= 0.0 or self.np_random.random() >= share:
            return
        from experiments.train_screen import block_map
        exit_row = level.platforms[-1].row
        start_row = level.floors[reached].row if reached < len(level.floors) else 0
        candidates = [
            f for f in level.floors[reached + 1:]
            if f.row > start_row + 1 and f.row + 3 < exit_row
        ]
        if not candidates:
            return
        max_count = max(1, int(decoy_cfg.get("max_count", 2)))
        count = int(self.np_random.integers(1, min(max_count, len(candidates)) + 1))
        chosen_idx = self.np_random.choice(len(candidates), size=count, replace=False)
        blocks = block_map.stage_blocks(self.emulator, self.config["view"].get("start_door", "door")).copy()
        n_rows, n_cols = blocks.shape
        placed = []
        for idx in chosen_idx:
            floor = candidates[int(idx)]
            col = int(floor.column + self.np_random.integers(0, floor.floor.width)) % n_cols
            r_bot, r_top = floor.row + 1, floor.row + 2
            if 0 <= r_bot < n_rows and 0 <= r_top < n_rows:
                blocks[r_bot, col] = block_map.DOOR
                blocks[r_top, col] = block_map.DOOR
                placed.append(((r_bot, col), (r_top, col)))
        if placed:
            self.blocks = blocks
            self.blocks_stage = self.reading.stage
            self._room_blocks_cache = (None, None)
            self.decoy_doors = placed

    def _item_slot(self):
        """Return (item_there, item_y) from NES pickup slot 0x0751 / 0x0750."""
        mem = self.emulator.memory()
        return int(states._byte(mem, 0x751)), int(states._byte(mem, 0x750))

    def _schedule_pickup(self, level, reached):
        """Optionally schedule one procedural stage pickup (Health Chalice or Harp) on an upcoming floor.

        When pickups.share <= 0 no random number is drawn, preserving exact RNG parity for older runs.
        """
        cfg = self.config.get("pickups", {})
        share = float(cfg.get("share", 0.0))
        if share <= 0.0 or self.np_random.random() >= share:
            return
        candidates = list(level.floors[reached + 1:max(reached + 2, len(level.floors) - 1)])
        if not candidates:
            return
        floor = candidates[int(self.np_random.integers(len(candidates)))]
        col = int(floor.column + self.np_random.integers(0, floor.floor.width)) % levels.COLUMNS
        item_alt = standing_altitude(floor) + 6
        item_x = (col * levels.BLOCK + levels.BLOCK // 2) % 256
        chalice_share = float(cfg.get("chalice_share", 0.65))
        item_kind = 1 if self.np_random.random() < chalice_share else 0
        self.pending_pickup = (item_alt, item_x, item_kind)
        self._maybe_spawn_pickup()

    def _maybe_spawn_pickup(self):
        """Poke the scheduled pickup into NES RAM slot 0x0750 once its altitude scrolls into view."""
        if self.pending_pickup is None or self.reading.status != states.PLAYING:
            return
        item_alt, item_x, item_kind = self.pending_pickup
        y = int(self.reading.height + 240 - item_alt)
        if 16 <= y <= 212:
            self.emulator._data.memory.assign(0x750, "|u1", y)
            self.emulator._data.memory.assign(0x751, "|u1", 129)
            self.emulator._data.memory.assign(0x752, "|u1", int(item_kind))
            self.emulator._data.memory.assign(0x753, "|u1", int(item_x))
            self.emulator._data.memory.assign(0x754, "|u1", 248)
            self.emulator._data.memory.assign(0x755, "|u1", 0)
            self.emulator._data.memory.assign(0x756, "|u1", 0)
            self.emulator._data.memory.assign(0x757, "|u1", 0)
            self.pending_pickup = None
            self._item_before = (129, y)

    def _heart_count(self):
        """The hearts Pit holds, as the screen shows them (0x14A: 30 read with ♥030 on the screen, log run 118)."""
        return states._byte(self.emulator.memory(), HEART_COUNT)

    def _hearts_paid(self):
        """Pay per_heart each time the heart count goes up: a heart collected (log run 118)."""
        count = self._heart_count()
        paid = 0.0
        if count > self.hearts_before:
            self.hearts += 1
            paid = self.pay.settings.get("per_heart", 0.0)
        self.hearts_before = count
        return paid

    def _score(self):
        memory = self.emulator.memory()[0]
        return bytes(memory[0x131:0x134])

    def _put_him_at(self, level, line, start):
        """Write the level in and leave Pit standing on floor number `start`, or a later one. Gives (the floor, the frame).

        Floor 0 is where the level begins. A later floor is reached by playing the proof's buttons until he
        stands on it, then a moment with no buttons. If that leaves him anywhere else, he gets the true start.
        With ready-made starts (ready.py) the game is loaded at those moments and not played to them; it ends the same.
        """
        if getattr(self, "world3", False) and self.layout_w3 is not None:
            self.emulator.load(self.layout_w3)
            screens = gym_maker.to_screens_w3(level)
            levels.install_w3(self.emulator, screens, enemies=False)
            self.plain_step((), levels.W3_LEAD_IN)
            return 0, levels.W3_LEAD_IN
        ready_made = self.ready_of.get(line["kind"])
        ready = ready_made.of(line) if ready_made and not getattr(self, "battle", False) else None
        if ready:
            self.emulator.load(ready_made.snapshot(ready["start"]))
            self.plain_step(())   # the last frame of the lead-in, played here so that the picture is drawn
        else:
            self.emulator.load(self.layout)
            screens = gym_maker.to_screens(level)
            if getattr(self, "battle", False) and not self.config["battle"].get("door", True):
                # Battle arena without an exit door so episodes end only on death or timeout.
                screens = gym_maker.to_screens(level, door=False)
            levels.install(self.emulator, screens, keep_exit=False)
            self.plain_step((), LEAD_IN)
        if not start:
            return 0, LEAD_IN
        reached = None
        if ready:
            later = [(floor, frame, place) for floor, frame, place in ready["floors"] if floor >= start]
            if later:
                reached, frame, place = later[0]
                self.emulator.load(ready_made.snapshot(place))
        else:
            for reached, frame in arrivals(self.plain_step, lambda: states.read(self.emulator), level, line,
                                           self.config["reward"], self.config["frames_per_step"]):
                if reached >= start:
                    break
            else:
                reached = None
        if reached is None:
            return self._put_him_at(level, line, 0)
        self.plain_step((), self.config["starts"]["settle_frames"])
        frame += self.config["starts"]["settle_frames"]
        here = platform_under(level, states.read(self.emulator))
        if here is None:
            return self._put_him_at(level, line, 0)
        return max(here, reached), frame

    def _mark_block(self):
        across, up = self._block(self.reading)
        if 0 <= up < MOST_BLOCK_ROWS:
            self.stood[up, across] = True

    def _real_stage(self, options):
        """Is this attempt on the real stage 1 (D-040, log run 120)? In the share `real_stage.share` of attempts, or
        as options["real_stage"] says. With the share at 0 no random number is drawn, so older runs are unchanged."""
        if "real_stage" in options:
            return bool(options["real_stage"])
        share = self.config.get("real_stage", {}).get("share", 0.0)
        return share > 0 and bool(self.np_random.random() < share)

    def _reset_real(self, options):
        """Begin an attempt on the game's own stage 1 (D-040): from its start, or in the share `part_way_share` from
        a saved game just below a place that kills him (real_starts.py), at random health. Pays `per_height` for each
        `height_step` pixels of new height, `cleared` for going out of the stage's exit door, the usual cost for each
        hit; ends at a death, after `seconds`, or after `stall_seconds` with no new height."""
        real = self.config["real_stage"]
        if "lobby" not in self.made:
            self.made["lobby"] = gym_maker.make_level("flat", 0)
        part_way = options.get("part_way")
        if part_way is None:
            part_way = bool(self.np_random.random() < real.get("part_way_share", 0.0))
        if part_way:
            if not hasattr(self, "real_starts"):
                folder = POOLS / real["starts"]
                index = json.loads((folder / "index.json").read_text())["starts"]
                self.real_starts = [(start, (folder / start["file"]).read_bytes()) for start in index]
            start, saved = self.real_starts[int(self.np_random.integers(len(self.real_starts)))]
            self.emulator.load(saved)
            full = self.config["reward"]["full_health"]
            self.emulator._data.memory.assign(states.constant("address_health"), "|u1", int(self.np_random.integers(1, full + 1)))
            self.plain_step((), 1)
            self.line = {"kind": "real-stage-1", "seed": start["height"]}
        else:
            self.emulator.load(self.layout)   # the game's own stage 1, as it is in memory before any level of ours
            self.plain_step((), LEAD_IN)
            self.line = {"kind": "real-stage-1", "seed": 0}
        self.level, self.fell_back, self.battle, self.room_layout = self.made["lobby"], False, False, None
        self.enemies_on, self.kills = True, 0
        self.score_before = self._score()
        self.hearts, self.hearts_before = 0, self._heart_count()
        self.reading = states.read(self.emulator)
        picture = self._picture()
        self.pictures.extend([picture] * self.pictures.maxlen)
        self.away_from = None
        self.pending_pickup = None
        self.pickups_collected = 0
        self._item_before = (0, 248)
        self.stood = np.zeros((MOST_BLOCK_ROWS, FULL_WIDTH // self.config["reward"]["block_pixels"]), bool)
        self._mark_block()
        self.blocks_stage = self.raw_blocks = self.last_seen = self.enemies_before = None   # the map view reads the real stage's blocks
        self.pay = Pay(self.level, dict(self.config["reward"], per_platform=0.0, door=real["cleared"]), self.reading)
        self.first_up = self.best_up = self.altitude(self.reading)
        self.heights_paid = self.since_progress = 0
        self.step_limit = real["seconds"] * FRAMES_A_SECOND // self.config["frames_per_step"]
        self.stall_limit = real["stall_seconds"] * FRAMES_A_SECOND // self.config["frames_per_step"]
        self.steps = 0
        self._last_held = ()
        return self._observe(), {}

    def _real_height_paid(self, before, reading):
        """On the real stage: pay per_height for each height_step of new height; follow doorways as the stage env
        does (a jump in the height reading of more than 40 is a doorway; nothing is paid until he is back)."""
        real = self.config["real_stage"]
        if reading.status != states.PLAYING or before.status != states.PLAYING:
            return 0.0
        jumped = abs(reading.height - before.height) > 40
        if jumped and self.away_from is None:
            self.away_from = before.height
            return 0.0
        if jumped and abs(reading.height - self.away_from) <= 40:
            self.away_from = None
        if self.away_from is not None:
            return 0.0
        up = self.altitude(reading)
        if up > self.best_up:
            self.best_up, self.since_progress = up, 0
            steps = (self.best_up - self.first_up) // real["height_step"]
            if steps > self.heights_paid:
                paid, self.heights_paid = (steps - self.heights_paid) * real["per_height"], steps
                return paid
        return 0.0

    def _nose_room(self, options):
        """Is this attempt in the nose room (log run 117)? In the share `nose_room.share` of attempts, or as
        options["nose_room"] says. With the share at 0 no random number is drawn, so older runs are not changed."""
        if "nose_room" in options:
            return bool(options["nose_room"])
        share = self.config.get("nose_room", {}).get("share", 0.0)
        return share > 0 and bool(self.np_random.random() < share)

    def _reset_room(self):
        """Begin an attempt in a made-up nose room (nose_room.py): a flat made-up level whose start has a door to
        room 34, the room's ledges placed with this attempt's random numbers, Pit walked in and left at full
        health once the noses are there (D-011: a practice drill). Pays each nose killed, costs each point of
        health lost, holds the door shut until every nose is dead, and pays `nose_room.cleared` for going out
        then (exit door stays locked until all 8 noses are defeated)."""
        room = self.config["nose_room"]
        if "lobby" not in self.made:
            self.made["lobby"] = gym_maker.make_level("flat", 0)
        lobby = self.made["lobby"]
        self.emulator.load(self.layout)
        levels.install(self.emulator, gym_maker.to_screens(lobby), keep_exit=False)
        self.room_layout = nose_room.made_up(self.np_random)
        levels._poke(self.emulator, nose_room.LAYOUT, self.room_layout)
        levels._poke(self.emulator, nose_room.DOOR_LIST, bytes([0, 0, nose_room.DOOR_WHERE, nose_room.ROOM, 0xFF]))
        levels._poke(self.emulator, levels.DOORS, nose_room.DOOR_LIST.to_bytes(2, "little"))
        self.plain_step((), LEAD_IN)
        self.plain_step(("LEFT",), 8)
        for _ in range(180):
            if len(self._noses(alive=True)) == 8:
                break
            self.plain_step((), 1)
        raw = states.read(self.emulator)
        if raw.height != nose_room.HEIGHT_IN_ROOM or not self._noses(alive=True):
            raise RuntimeError(f"Pit did not get into the nose room (height {raw.height}, noses {len(self._noses(alive=True))})")
        full = self.config["reward"]["full_health"]
        lowest = room.get("lowest_health", full)   # random starting health in [lowest, full]
        health = int(self.np_random.integers(lowest, full + 1)) if lowest < full else full
        self.emulator._data.memory.assign(states.constant("address_health"), "|u1", health)
        self.level, self.line, self.fell_back, self.battle = lobby, {"kind": "nose-room", "seed": -1}, False, False
        self.enemies_on, self.kills, self.had_noses, self.door_open = True, 0, len(self._noses(alive=True)), False
        self.score_before = self._score()
        self.hearts, self.hearts_before = 0, self._heart_count()
        self.noses_before = self._noses()
        self.reading = replace(states.read(self.emulator), height=0)
        picture = self._picture()
        self.pictures.extend([picture] * self.pictures.maxlen)
        self.away_from = None
        self.decoy_doors = []
        self._decoy_hit = set()
        self.pending_pickup = None
        self.pickups_collected = 0
        self._item_before = (0, 248)
        self.stood = np.zeros((MOST_BLOCK_ROWS, FULL_WIDTH // self.config["reward"]["block_pixels"]), bool)
        self._mark_block()
        self.blocks, self.blocks_stage = nose_room.blocks(self.emulator, self.room_layout, False), self.reading.stage
        self.raw_blocks = None
        self.last_seen = self.enemies_before = None
        self.pay = Pay(lobby, dict(self.config["reward"], per_platform=0.0, door=0.0, door_hp_bonus=0.0,
                                   per_kill=room["per_kill"], kills_paid_per_floor=10 ** 6), self.reading)
        self.step_limit = room["seconds"] * FRAMES_A_SECOND // self.config["frames_per_step"]
        self.steps = 0
        self._last_held = ()
        return self._observe(), {}

    def _noses(self, alive=False):
        """{slot: kind} of the nose room's noses now: 105 and 106 alive, 107 hit and dying (left out with alive)."""
        from experiments.train_screen.enemy_list import ram
        memory = ram(self.emulator)
        kinds = nose_room.NOSES[:2] if alive else nose_room.NOSES
        return {slot: memory[slot + 1] for slot in nose_room.NOSE_SLOTS if memory[slot] not in (0, 248) and memory[slot + 1] in kinds}

    def _judge_room(self):
        """judge() in the nose room."""
        before = self.reading
        raw = states.read(self.emulator)
        out = raw.height != nose_room.HEIGHT_IN_ROOM
        reading = self.reading = raw if out else replace(raw, height=0)
        self.pictures.append(self._picture())
        self.steps += 1
        reward = 0.0
        if not out:
            reward = self.pay.after(reading)
        reward += self._hearts_paid()
        noses = self._noses()
        for slot, kind in noses.items():
            if kind == 107 and self.noses_before.get(slot) != 107:   # a nose hit enough to die
                self.kills += 1
                reward += self.pay.killed()
        self.noses_before = noses
        if not self.door_open and not self._noses(alive=True):
            self.door_open = True   # every nose is dead: the door opens, and the map shows it as a door
            self.blocks = nose_room.blocks(self.emulator, self.room_layout, True)
        if out and self.pay.ended is None:
            self.pay.ended = CLEARED if self.door_open else "left"
            if self.door_open:
                reward += self.config["nose_room"]["cleared"]
        if not out and reading.status == states.PLAYING == before.status and self.altitude(reading) == self.altitude(before):
            self._mark_block()
        if self.pay.ended is None and self.steps >= self.step_limit:
            self.pay.out_of_time()
        ended = self.pay.ended
        info = {}
        if ended:
            info["episode_summary"] = {"kind": "nose-room", "seed": -1, "ended": ended, "began_at": 0, "reached": 0,
                                       "floors": 1, "health_lost": self.pay.health_lost, "steps": self.steps,
                                       "fell_back": False, "enemies": 1, "kills": self.kills, "battle": 2, "hearts": self.hearts}
        return self._observe(), reward, ended in ENDS or ended == "left", ended not in (None, *ENDS, "left"), info

    def step(self, action):
        if self.sticky_action_prob > 0.0 and self._last_action is not None and self.np_random.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_action = action
        held = self.held(action)
        self._last_held = held
        if getattr(self, "wave_mode", False):
            return self._step_wave(action)
        if self.room:
            return self._step_room(action)
        self.emulator.step(held, self.config["frames_per_step"])
        return self.judge()

    def _step_room(self, action):
        """A choice in the nose room, one frame at a time: while the door is shut he is kept off the spot in front of it."""
        for _ in range(self.config["frames_per_step"]):
            self.emulator.step(self.held(action), 1)
            if not self.door_open:
                memory = self.emulator.memory()
                if states._byte(memory, 0x723) > nose_room.HELD_AT_X and states._byte(memory, 0x720) >= nose_room.BASE_Y:
                    self.emulator._data.memory.assign(0x723, "|u1", nose_room.HELD_AT_X)
        return self._judge_room()

    def judge(self):
        """Look at the game after a choice has been played, and say what it was worth and whether the attempt is over."""
        before = self.reading
        reading = self.reading = states.read(self.emulator)
        self.pictures.append(self._picture())
        self.steps += 1
        reward = self.pay.after(reading)
        reward += self._hearts_paid()
        if not getattr(self, "battle", False) and not getattr(self, "real", False):
            item_there, item_y = self._item_slot()
            prev_there, prev_y = getattr(self, "_item_before", (0, 248))
            if prev_there == 129 and item_there == 128 and prev_y < 225 and reading.status == states.PLAYING:
                self.pickups_collected = getattr(self, "pickups_collected", 0) + 1
                pick_cfg = self.config.get("pickups", {})
                reward += float(pick_cfg.get("per_pickup", 0.0))
                full = self.config["reward"]["full_health"]
                healed = min(reading.health, full) - before.health
                if healed > 0:
                    reward += float(pick_cfg.get("per_hp_healed", 0.0)) * healed
            self._item_before = (item_there, item_y)
            self._maybe_spawn_pickup()
        if getattr(self, "decoy_doors", None):
            penalty = float(self.config.get("decoy_doors", {}).get("penalty", 0.0))
            if penalty > 0.0 and reading.status == states.PLAYING:
                across, up = self._block(reading)
                for idx, cells in enumerate(self.decoy_doors):
                    if idx not in self._decoy_hit and (up, across) in cells:
                        self._decoy_hit.add(idx)
                        reward -= penalty
        if getattr(self, "real", False):
            self.since_progress += 1
            reward += self._real_height_paid(before, reading)
            if self.pay.ended is None and self.since_progress >= self.stall_limit:
                self.pay.out_of_time()
        score = self._score()
        if score != self.score_before:   # the score goes up when an enemy is killed: counted, and paid only if per_kill is set
            self.kills += 1
            reward += self.pay.killed()
            self.score_before = score
        if reading.status == states.PLAYING == before.status and self.altitude(reading) == self.altitude(before):
            self._mark_block()   # he is standing, not in the air: light the block in the "been here" layer
        if self.pay.ended is None and self.steps >= self.step_limit:
            reward += self.pay.out_of_time()
        ended = self.pay.ended
        info = {}
        if ended:
            info["episode_summary"] = {"kind": self.level.kind, "seed": self.level.seed, "ended": ended,
                                       "began_at": self.pay.began_at, "reached": self.pay.reached,
                                       "floors": len(self.level.floors), "health_lost": self.pay.health_lost,
                                       "steps": self.steps, "fell_back": self.fell_back,
                                       "enemies": int(self.enemies_on), "kills": self.kills, "battle": int(self.battle),
                                       "hearts": self.hearts}
            if getattr(self, "real", False):   # the real stage: how high, in pixels, in place of floors (log run 120)
                info["episode_summary"].update(kind="real-stage-1", reached=int(self.best_up - self.first_up), floors=0, battle=3)
        return self._observe(), reward, ended in ENDS, ended not in (None, *ENDS), info
