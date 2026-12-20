"""Gymnasium RL environment wrapper around WaveArena (obs_v5 + clean_v2 compatible).

Supports:
- Plug-and-play evaluation with existing obs_v5 / clean_v2 models (e.g. 085@15).
- Training PPO agents directly on individual waves or the full 14-wave combat gauntlet.
"""

from collections import deque

import gymnasium as gym
import numpy as np

from experiments.train_screen import block_map, enemy_list
from experiments.train_screen.env import CLEAN_ACTIONS_V2, map_spaces
from experiments.wave_arena.arena import FULL_HEALTH, REAPETTE_ALIVE_KINDS, REAPETTE_SLOTS, WaveArena
from experiments.wave_arena.waves import WAVES
from src import state as states

DEFAULT_FRAMES_PER_STEP = 4
DEFAULT_STALL_STEPS = 600       # 40s timeout; resets to 0 every time Pit lands an arrow hit on an enemy
DEFAULT_HARD_MAX_STEPS = 1800   # 120s absolute cap per episode


class WaveArenaEnv(gym.Env):
    """Gymnasium environment for the single-screen Wave Arena combat gym."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        *,
        start_wave: int = 1,
        single_wave: bool = False,
        loop_waves: bool = True,
        wave_pool: list[int] | None = None,
        wave_weights: list[float] | None = None,
        frames_per_step: int = DEFAULT_FRAMES_PER_STEP,
        max_steps: int = DEFAULT_STALL_STEPS,
        hard_max_steps: int = DEFAULT_HARD_MAX_STEPS,
        intro_frames: int = 0,
        hit_frames: int = 0,
        clear_frames: int = 0,
        end_on_hit: bool = False,
        in_room_flag: bool = True,
        rom: str | None = None,
        emulator=None,
    ):
        super().__init__()
        self.start_wave = max(1, int(start_wave))
        self.single_wave = bool(single_wave)
        self.loop_waves = bool(loop_waves)
        self.wave_pool = list(wave_pool) if wave_pool else None
        self.wave_weights = None
        if wave_weights is not None:
            w = np.asarray(wave_weights, dtype=np.float64)
            self.wave_weights = w / w.sum()
        self.frames_per_step = max(1, int(frames_per_step))
        self.max_steps = int(max_steps)
        self.hard_max_steps = max(int(hard_max_steps), int(max_steps))
        self.end_on_hit = bool(end_on_hit)
        self.in_room_flag = bool(in_room_flag)

        self.arena = WaveArena(
            start_wave=self.start_wave,
            waves=WAVES,
            loop_waves=self.loop_waves,
            intro_frames=intro_frames,
            hit_frames=hit_frames,
            clear_frames=clear_frames,
            rom=rom,
            emulator=emulator,
        )
        self.observation_space = gym.spaces.Dict(map_spaces({"style": "map", "obs_version": 5}))
        self.action_space = gym.spaces.Discrete(len(CLEAN_ACTIONS_V2))

        self.steps = 0
        self.steps_since_shot = 0
        self._last_held: tuple[str, ...] = ()
        self._reset_obs_memory()

    def _reset_obs_memory(self) -> None:
        self._enemies_before = None
        self._enemy_vel_before = None
        self._dwell: dict[tuple[int, int], float] = {}
        self._pos_hist: deque[tuple[int, float]] = deque(maxlen=16)
        self._last_across: int | None = None
        self._unwrapped_x = 0.0
        self._best_up: int | None = None
        self._steps_since_best = 0
        self._steps_since_hit = 1000
        self._act_ema = [0.0, 0.0, 0.0, 0.0]
        self._pursuit_target_slot: int | None = None
        self._pursuit_best_dist: float | None = None
        self._pursuit_bonus_given = 0.0

    def _living_targets(self, now: dict[int, tuple[int, int, int]]) -> dict[int, tuple[int, int, int]]:
        """Filter enemy_list.enemies() down to ONLY living objective targets (never dropped hearts or fireballs)."""
        wave = self.arena.current_wave
        allowed_slots = set(wave.slots)
        allowed_kinds = set(wave.alive_kinds)
        if wave.mode == "reaper":
            # Aim at Reaper until 2 arrow hits landed, and always include active Reapette minions.
            if self.arena.reaper_hits >= wave.reaper_hits_needed:
                allowed_slots = set(REAPETTE_SLOTS)
                allowed_kinds = set(REAPETTE_ALIVE_KINDS)
            else:
                allowed_slots |= set(REAPETTE_SLOTS)
                allowed_kinds |= set(REAPETTE_ALIVE_KINDS)
        return {
            slot: val
            for slot, val in now.items()
            if slot in allowed_slots and (not allowed_kinds or val[0] in allowed_kinds)
        }

    def _env_kind(self) -> str:
        w = self.arena.current_wave.world
        if w == "world3":
            return "w3"
        if w == "fortress":
            return "fortress"
        return "w1"

    def _live_arena_window(self, ram: bytes, reading: states.GameState, env_kind: str) -> tuple[np.ndarray, np.ndarray]:
        """Build (base_layers (5, 18, 16), raw_window (18, 16)) with horizontal wrap from live WRAM 0x0500."""
        n_rows = 12 if env_kind == "fortress" else 15
        buf = np.frombuffer(ram, dtype=np.uint8, count=15 * block_map.COLUMNS, offset=0x500).reshape(15, block_map.COLUMNS)
        base = np.zeros((len(block_map.LAYERS), block_map.MAP_ROWS, block_map.COLUMNS), np.uint8)
        raw_win = np.zeros((block_map.MAP_ROWS, block_map.COLUMNS), np.uint8)
        pit_r_scr = max(0, min(n_rows - 1, (int(reading.y) - block_map.FEET) // block_map.BLOCK))
        pit_c_scr = ((int(reading.x) + 4) // block_map.BLOCK) % block_map.COLUMNS
        for r in range(block_map.MAP_ROWS):
            src_r = pit_r_scr + (r - block_map.PIT_ROW)
            for c in range(block_map.COLUMNS):
                src_c = (pit_c_scr + (c - block_map.PIT_COLUMN)) % block_map.COLUMNS
                if 0 <= src_r < n_rows:
                    t = int(buf[src_r, src_c])
                    raw_win[r, c] = t
                    k = block_map.kind_of_universal(t, start_door="solid")
                    if k == block_map.SOLID:
                        base[0, r, c] = 1
                    elif k == block_map.THIN:
                        base[1, r, c] = 1
                    elif k == block_map.DOOR:
                        base[2, r, c] = 1
                else:
                    base[4, r, c] = 1
        return base, raw_win

    def _observe(self) -> dict[str, np.ndarray]:
        emu = self.arena.emulator
        reading = states.read(emu)
        ram = enemy_list.ram(emu)
        pit_status = int(ram[0x0721])
        playing = pit_status in (0x80, 0x81)
        env_kind = self._env_kind()
        wraps = True  # Every Wave Arena room has open sides and horizontal wrap.

        obs_reading = states.GameState(
            health=reading.health,
            x=reading.x,
            y=reading.y,
            height=0,
            status=states.PLAYING if playing else reading.status,
            stage=reading.stage,
        )

        shown, raw_window = self._live_arena_window(ram, obs_reading, env_kind)

        now = enemy_list.enemies(ram, wraps=wraps) if playing else {}
        prev = self._enemies_before if playing else None
        arrs = enemy_list.arrows(ram, wraps=wraps) if playing else {}
        tables = enemy_list.enemy_tables(emu) if playing else (None, None)
        stats = enemy_list.enemy_combat_stats(ram, now, tables) if playing else {}

        # Update temporal memory scalars for obs_v5.
        if playing:
            up, across = block_map.feet(obs_reading)
            cell = (up // block_map.BLOCK, (across // block_map.BLOCK) % block_map.COLUMNS)
            self._dwell = {k: v * 0.94 for k, v in self._dwell.items() if v * 0.94 >= 0.02}
            self._dwell[cell] = min(1.0, self._dwell.get(cell, 0.0) + 0.18)
            if self._last_across is not None:
                self._unwrapped_x += enemy_list._dx(across, self._last_across, wraps=wraps)
            self._last_across = across
            self._pos_hist.append((up, self._unwrapped_x))
            if self._best_up is None or up > self._best_up:
                self._best_up = up
                self._steps_since_best = 0
            else:
                self._steps_since_best += 1
            self._steps_since_hit = min(self._steps_since_hit + 1, 1000)

            held = self._last_held
            ax = (1.0 if "RIGHT" in held else 0.0) - (1.0 if "LEFT" in held else 0.0)
            ay = (1.0 if "UP" in held else 0.0) - (1.0 if "DOWN" in held else 0.0)
            aj = 1.0 if "A" in held else 0.0
            ab = 1.0 if "B" in held else 0.0
            a = 0.35
            self._act_ema = [
                (1 - a) * self._act_ema[0] + a * ax,
                (1 - a) * self._act_ema[1] + a * ay,
                (1 - a) * self._act_ema[2] + a * aj,
                (1 - a) * self._act_ema[3] + a * ab,
            ]

        if len(self._pos_hist) >= 2:
            du = self._pos_hist[-1][0] - self._pos_hist[0][0]
            dx_net = self._pos_hist[-1][1] - self._pos_hist[0][1]
        else:
            du, dx_net = 0.0, 0.0
        mem_scalars = (
            float(np.clip(self._steps_since_best / 120.0, 0.0, 1.0)),
            float(np.clip(du / 64.0, -1.0, 1.0)),
            float(np.clip(dx_net / 64.0, -1.0, 1.0)),
            float(np.clip(self._steps_since_hit / 60.0, 0.0, 1.0)),
            float(self._act_ema[0]),
            float(self._act_ema[1]),
            float(self._act_ema[2]),
            float(self._act_ema[3]),
        )

        # Aim goal vector strictly at the nearest LIVING objective enemy (never dropped hearts or fireballs).
        goal_dx, goal_dy = 0.0, 0.0
        living = self._living_targets(now)
        if living:
            nearest_slot, nearest = min(living.items(), key=lambda kv: abs(kv[1][1]) + 1.5 * abs(kv[1][2]))
            goal_dx = float(np.clip(nearest[1] / 128.0, -1.0, 1.0))
            goal_dy = float(np.clip(nearest[2] / 120.0, -1.0, 1.0))
            self._last_nearest_living = (nearest_slot, nearest[1], nearest[2])
        else:
            self._last_nearest_living = None

        cursed = bool(ram[0x006F])
        obs = {
            "map": block_map.layers_v5(
                shown,
                now,
                prev,
                arrs,
                stats,
                recent_dwell=self._dwell if playing else None,
                reading=obs_reading if playing else None,
                raw_window=raw_window if playing else None,
                wraps=wraps,
            ),
            "numbers": block_map.numbers_v5(
                obs_reading,
                ram,
                FULL_HEALTH,
                in_room=self.in_room_flag,
                memory_scalars=mem_scalars,
                goal_dx=goal_dx,
                goal_dy=goal_dy,
                wraps=wraps,
                cursed=cursed,
            ),
            "entities": enemy_list.entities_v5(
                now,
                prev,
                vel_before=self._enemy_vel_before,
                combat_stats=stats,
                env_kind=env_kind,
                in_room=self.in_room_flag,
                wraps=wraps,
            ),
        }
        self._enemies_before = now if playing else None
        self._enemy_vel_before = enemy_list.enemy_velocities(now, prev, wraps=wraps) if playing else None
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "wave" in options:
            wave_num = int(options["wave"])
        elif self.wave_pool:
            idx = int(self.np_random.choice(len(self.wave_pool), p=self.wave_weights))
            wave_num = int(self.wave_pool[idx])
        else:
            wave_num = self.start_wave
        self.steps = 0
        self.steps_since_shot = 0
        self._last_held = ()
        self._last_nearest_living = None
        self._reset_obs_memory()
        self.arena.start_round(wave_num, reset_deaths=True, show_intro=(self.arena.intro_frames > 0))
        return self._observe(), self._info()

    def step(self, action):
        buttons = CLEAN_ACTIONS_V2[int(action)]
        self._last_held = buttons
        ev = self.arena.step(buttons, frames=self.frames_per_step)
        self.steps += 1
        if ev.shot_enemy:
            self.steps_since_shot = 0
            self._pursuit_target_slot = None
            self._pursuit_best_dist = None
            self._pursuit_bonus_given = 0.0
        else:
            self.steps_since_shot += 1

        reward = -0.004
        reward += 2.0 * ev.kills
        reward += 0.65 * ev.enemy_damage
        reward += 2.5 * ev.reaper_hits

        if ev.wave_cleared:
            reward += 10.0
            self.steps_since_shot = 0
            self._reset_obs_memory()
        if ev.hit:
            reward -= 3.0
            self._steps_since_hit = 0
            self.steps_since_shot = 0
            self._reset_obs_memory()

        obs = self._observe()

        # Capped, non-exploitable platform-elevation pursuit shaping: teaches Pit to climb up through
        # thin fall-through floors onto platforms where enemies perch instead of waiting on the ground.
        if (
            self.arena.phase == "fight"
            and not ev.hit
            and not ev.wave_cleared
            and self._last_nearest_living is not None
        ):
            t_slot, t_dx, t_dy = self._last_nearest_living
            dist = 1.6 * abs(t_dy) + 0.4 * abs(t_dx)
            if t_slot != self._pursuit_target_slot:
                self._pursuit_target_slot = t_slot
                self._pursuit_best_dist = dist
                self._pursuit_bonus_given = 0.0
            elif self._pursuit_best_dist is not None and dist < self._pursuit_best_dist - 4.0:
                gain = min(0.8 - self._pursuit_bonus_given, (self._pursuit_best_dist - dist) * 0.004)
                if gain > 0.0:
                    reward += gain
                    self._pursuit_bonus_given += gain
                self._pursuit_best_dist = dist

        terminated = False
        if self.end_on_hit and ev.hit:
            terminated = True
        if self.single_wave and ev.wave_cleared:
            terminated = True
        if self.arena.done_all_waves:
            terminated = True

        # Timeout resets every time Pit shoots/hits an enemy; only truncates on stall or absolute hard cap.
        truncated = (not terminated) and (
            self.steps_since_shot >= self.max_steps or self.steps >= self.hard_max_steps
        )
        info = self._info()
        info["events"] = ev
        info["steps_since_shot"] = self.steps_since_shot
        return obs, float(reward), terminated, truncated, info

    def _info(self) -> dict:
        return {
            "round_num": self.arena.round_num,
            "wave_name": self.arena.current_wave.name,
            "round_deaths": self.arena.round_deaths,
            "total_deaths": self.arena.total_deaths,
            "wave_kills": self.arena.wave_kills,
            "wave_target": self.arena.wave_target,
            "phase": self.arena.phase,
        }

    def render(self):
        return self.arena.render()

    def close(self):
        self.arena.close()
