"""Core WaveArena engine running the real NES Kid Icarus ROM in a non-scrolling horizontal-wrap arena.

Features:
- Fixed single-screen arena with hard & fall-through floors, unbroken solid bottom floor, and no side walls.
- Wave-by-wave progression through Underworld, Skyworld, and Fortress enemies.
- Remaining-flier respawn trimming: if Pit kills some fliers and the rest leave the screen, only the
  remaining unkilled count flies back in.
- Special cases:
  * Reaper: shoot him twice with arrows AND kill one wave (4) of his Reapette minions, then he disappears.
  * Eggplant Wizard: jump cleanly over him without turning into an eggplant (or getting hit).
- One-hit wave restart: any contact damage, projectile hit, eggplant curse, or death increments the
  current round's skull death counter and cleanly restarts that wave.
- Authentic Kid Icarus NES font HUD & pre-wave banners ("Wave N, <enemy name>... FIGHT!").
"""

from dataclasses import dataclass

import numpy as np

from experiments.fake_levels import level, wizard_room
from experiments.wave_arena import font as ki_font
from experiments.wave_arena.waves import (
    FORTRESS_ARENA_PIECES,
    WAVES,
    WORLD1_ARENA_PIECES,
    WORLD3_ARENA_PIECES,
    WaveSpec,
)
from src import state as states
from src.emulator import Emulator

SCROLL_LOCK_ADDR = 0x005C
SCROLL_LOCK_BIT = 0x40
HEALTH_ADDR = 0x00A6
CURSED_ADDR = 0x006F
PIT_Y_ADDR = 0x0720
PIT_STATUS_ADDR = 0x0721
PIT_X_ADDR = 0x0723
PIT_IFRAMES_ADDR = 0x0728
SCORE_ADDR = 0x0131
FULL_HEALTH = 7

REAPER_SLOT = 0x0760
REAPETTE_SLOTS = (0x07A0, 0x07A8, 0x07B0, 0x07B8)
REAPETTE_ALIVE_KINDS = (8, 9, 10)
WIZARD_SLOT = 0x0780
EMPTY_OBJ_8 = (0xF8, 0, 0, 0, 0, 0, 0, 0)
EMPTY_OBJ_16 = EMPTY_OBJ_8 * 2
# Enemy OAM sprite range (sprites 0..15 hold HUD + Pit + arrows; sprite 63 holds HUD heart).
ENEMY_OAM_SPRITES = range(16, 63)

# Phase durations (in NES frames at 60 fps).
INTRO_FRAMES_DEFAULT = 96       # ~1.6s: 48f "Wave N, Name..." + 48f "... FIGHT!"
INTRO_FIGHT_SPLIT = 48
HIT_FLASH_FRAMES = 32           # brief hit feedback before wave restart
CLEAR_FLASH_FRAMES = 48         # brief clear celebration before next wave


def _wrap_dx(a: int, b: int) -> int:
    """Signed shortest horizontal distance (a - b) on a 256-pixel horizontal-wrap screen."""
    return (int(a) - int(b) + 128) % 256 - 128


@dataclass
class StepEvents:
    """Per-step event summary returned by WaveArena.step() for RL rewards, logging, and UI."""

    kills: int = 0
    enemy_damage: int = 0
    reaper_hits: int = 0
    reapette_kills: int = 0
    hit: bool = False
    wave_cleared: bool = False
    wizard_jumped: bool = False
    phase: str = "fight"
    round_num: int = 1
    round_deaths: int = 0
    total_deaths: int = 0

    @property
    def shot_enemy(self) -> bool:
        """True if Pit landed any arrow damage or kill on an enemy this step."""
        return (self.kills > 0) or (self.enemy_damage > 0) or (self.reaper_hits > 0) or (self.reapette_kills > 0)


class WaveArena:
    """Single-screen wave combat arena running on the real NES Kid Icarus emulator."""

    def __init__(
        self,
        *,
        start_wave: int = 1,
        waves: tuple[WaveSpec, ...] = WAVES,
        loop_waves: bool = True,
        intro_frames: int = INTRO_FRAMES_DEFAULT,
        hit_frames: int = HIT_FLASH_FRAMES,
        clear_frames: int = CLEAR_FLASH_FRAMES,
        rom: str | None = None,
        emulator: Emulator | None = None,
    ):
        self.waves = tuple(waves)
        self.loop_waves = bool(loop_waves)
        self.intro_frames = int(intro_frames)
        self.hit_frames = int(hit_frames)
        self.clear_frames = int(clear_frames)
        self.rom = rom

        self.emulator: Emulator | None = emulator
        self._snapshots: dict[tuple[str, int], bytes] = {}

        # Round / wave state
        self.round_num = max(1, int(start_wave))
        self.round_deaths = 0
        self.total_deaths = 0
        self.phase = "intro"
        self.phase_timer = 0
        self.done_all_waves = False

        # Active wave combat trackers
        self.wave_kills = 0
        self.wave_target = 0
        self.reaper_hits = 0
        self.reapettes_killed = 0
        self._reaper_prev_hp = 10
        self._reaper_prev_reapettes: set[int] = set()
        self._enemy_prev_hp: dict[int, int] = {}
        self._score_before = (0, 0, 0)
        self._health_before = FULL_HEALTH
        self._spawner_enabled = False
        self._fortress_alive_slots: set[int] = set()
        self._patrol_alive_slots: set[int] = set()
        self._wiz_prev_dx: int | None = None
        self._wiz_crossed_above = False
        self._wiz_safe_frames = 0
        self._last_banner_frame: np.ndarray | None = None

        self._ensure_emulator()
        self.start_round(self.round_num, reset_deaths=True)

    @property
    def current_wave(self) -> WaveSpec:
        idx = (self.round_num - 1) % len(self.waves)
        return self.waves[idx]

    @property
    def wave_cycle(self) -> int:
        return (self.round_num - 1) // len(self.waves)

    def _ensure_emulator(self) -> None:
        if self.emulator is None:
            self.emulator = Emulator(rom=self.rom)

    def close(self) -> None:
        if self.emulator is not None:
            self.emulator.close()
            self.emulator = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _byte(self, addr: int) -> int:
        return states._byte(self.emulator.memory(), addr)

    def _score(self) -> tuple[int, int, int]:
        mem = self.emulator.memory()
        return (
            states._byte(mem, SCORE_ADDR),
            states._byte(mem, SCORE_ADDR + 1),
            states._byte(mem, SCORE_ADDR + 2),
        )

    def _get_snapshot(self, wave: WaveSpec) -> bytes:
        """Lazily build and cache a clean emulator snapshot for this wave's world/arena."""
        key = (wave.world, wave.fortress_enemy if wave.world == "fortress" else 0)
        if key in self._snapshots:
            return self._snapshots[key]

        # Re-create fresh Emulator from power-on to boot into the requested world cleanly.
        if self.emulator is not None:
            self.emulator.close()
        self.emulator = Emulator(rom=self.rom)

        if wave.world == "world1":
            level.to_layout(self.emulator)
            level.install(self.emulator, [list(WORLD1_ARENA_PIECES), []], enemies=False, keep_exit=False)
            self.emulator.step((), level.PLAY_BEGINS - level.LAYOUT_ARRIVES)
            self.emulator._data.memory.assign(SCROLL_LOCK_ADDR, "|u1", SCROLL_LOCK_BIT)
            self.emulator._data.memory.assign(HEALTH_ADDR, "|u1", FULL_HEALTH)
            self.emulator.step((), 1)
        elif wave.world == "world3":
            level.to_layout_w3(self.emulator)
            level.install_w3(self.emulator, [list(WORLD3_ARENA_PIECES), []], enemies=False)
            self.emulator.step((), level.W3_LEAD_IN)
            self.emulator._data.memory.assign(SCROLL_LOCK_ADDR, "|u1", SCROLL_LOCK_BIT)
            self.emulator._data.memory.assign(HEALTH_ADDR, "|u1", FULL_HEALTH)
            self.emulator.step((), 1)
        elif wave.world == "fortress":
            def clear_all_doors():
                for room_idx in range(64):
                    b0, _ = level._peek(self.emulator, 0x70AF + 2 * room_idx, 2)
                    level._poke(self.emulator, 0x70AF + 2 * room_idx, [b0, 0x00])

            wizard_room.into_fortress(
                self.emulator,
                list(FORTRESS_ARENA_PIECES),
                wave.fortress_enemy,
                clear_all_doors,
            )
            # Wait until fortress room enemies have populated their slots.
            target_slots = len(wave.slots)
            for _ in range(120):
                self.emulator.step((), 1)
                if len(self._active_slots(wave.slots)) >= target_slots:
                    break
            # Place Pit cleanly on the left side of the bottom solid floor (row 11 -> y=171), full HP, uncursed.
            self.emulator._data.memory.assign(PIT_X_ADDR, "|u1", 28)
            self.emulator._data.memory.assign(PIT_Y_ADDR, "|u1", 171)
            self.emulator._data.memory.assign(HEALTH_ADDR, "|u1", FULL_HEALTH)
            self.emulator._data.memory.assign(CURSED_ADDR, "|u1", 0)
            self.emulator._data.memory.assign(PIT_IFRAMES_ADDR, "|u1", 0)
            for slot in wave.trim_slots:
                level._poke(self.emulator, slot, EMPTY_OBJ_8)
            if wave.mode == "fortress_kill":
                # Keep every fortress enemy a fair distance from Pit's starting spot (x=28, y=171) so he is never spawn-hit.
                mem_now = self.emulator.memory()
                for idx, slot in enumerate(self._active_slots(wave.slots, wave.alive_kinds)):
                    ex = states._byte(mem_now, slot + 3)
                    ey = states._byte(mem_now, slot + 0)
                    if abs(_wrap_dx(ex, 28)) < 56 and abs(ey - 171) < 40:
                        level._poke(self.emulator, slot + 3, [(136 + idx * 28) % 256])
            elif wave.mode == "eggplant_wizard":
                # Keep one Eggplant Wizard standing cleanly in the center of the bottom floor.
                level._poke(self.emulator, 0x0760, EMPTY_OBJ_16)
                level._poke(self.emulator, 0x0778, EMPTY_OBJ_8)
                level._poke(self.emulator, WIZARD_SLOT + 0, [171])
                level._poke(self.emulator, WIZARD_SLOT + 3, [144])
                level._poke(self.emulator, 0x0798, EMPTY_OBJ_8)
            self._hide_enemy_oam()
            self.emulator.step((), 1)
        else:
            raise ValueError(f"unknown world: {wave.world}")

        snap = self.emulator.save()
        self._snapshots[key] = snap
        return snap

    def _is_living_kind(self, kind: int, alive_kinds: tuple[int, ...] = ()) -> bool:
        if alive_kinds:
            return kind in alive_kinds
        return kind < 128 and kind != 107

    def _any_active_in(self, slots: tuple[int, ...], alive_kinds: tuple[int, ...] = ()) -> bool:
        mem = self.emulator.memory()
        for slot in slots:
            y = states._byte(mem, slot)
            k = states._byte(mem, slot + 1)
            if y not in (0, 248) and self._is_living_kind(k, alive_kinds):
                return True
        return False

    def _active_slots(self, slots: tuple[int, ...], alive_kinds: tuple[int, ...] | None = None) -> list[int]:
        if alive_kinds is None:
            alive_kinds = self.current_wave.alive_kinds
        mem = self.emulator.memory()
        out = []
        for slot in slots:
            y = states._byte(mem, slot)
            k = states._byte(mem, slot + 1)
            if y not in (0, 248) and self._is_living_kind(k, alive_kinds):
                out.append(slot)
        return out

    def _hide_enemy_oam(self) -> None:
        """Clear enemy OAM sprite Y positions so trimmed/cleared enemy slots never leave frozen ghost sprites."""
        for spr in ENEMY_OAM_SPRITES:
            self.emulator._data.memory.assign(0x0200 + spr * 4, "|u1", 0xF8)

    def _clear_enemy_slot(self, slot: int, *, wide: bool = False) -> None:
        """Clear an enemy RAM slot and wipe stale enemy OAM sprites (living enemies redraw on the next frame)."""
        level._poke(self.emulator, slot, EMPTY_OBJ_16 if wide else EMPTY_OBJ_8)
        self._hide_enemy_oam()

    def _set_enemy_table(self, wave: WaveSpec, enabled: bool) -> None:
        if wave.table_slot is None:
            return
        tables = level.W3_ENEMY_TABLES if wave.world == "world3" else level.ENEMY_TABLES
        val = wave.table_val if enabled else 0
        # Write both index 0 and index 1 because 0x04D1 is 1 on our 2-screen scroll-locked arena.
        for idx, addr in enumerate(tables):
            if idx == wave.table_slot:
                level._poke(self.emulator, addr, [val, val] + [0] * 10)
            else:
                level._poke(self.emulator, addr, [0] * 12)
        self._spawner_enabled = enabled

    def _clear_all_enemies(self) -> None:
        for base in range(0x0760, 0x0800, 8):
            level._poke(self.emulator, base, EMPTY_OBJ_8)
        self._hide_enemy_oam()

    def start_round(self, round_num: int, *, reset_deaths: bool = True, show_intro: bool = True) -> None:
        """Load the specified 1-based round and initialize its wave state."""
        self.round_num = max(1, int(round_num))
        if reset_deaths:
            self.round_deaths = 0
        self.done_all_waves = False
        self._load_current_wave(show_intro=show_intro)

    def _load_current_wave(self, *, show_intro: bool = True) -> None:
        wave = self.current_wave
        snap = self._get_snapshot(wave)
        self.emulator.load(snap)

        # Ensure full HP, no curse, no iframes, scroll lock engaged.
        self.emulator._data.memory.assign(HEALTH_ADDR, "|u1", FULL_HEALTH)
        self.emulator._data.memory.assign(CURSED_ADDR, "|u1", 0)
        self.emulator._data.memory.assign(PIT_IFRAMES_ADDR, "|u1", 0)
        if wave.world in ("world1", "world3"):
            self.emulator._data.memory.assign(SCROLL_LOCK_ADDR, "|u1", SCROLL_LOCK_BIT)

        # Scale wave target slightly on subsequent loops through the full roster (keep special waves clean).
        extra = self.wave_cycle if wave.mode in ("ground_drip", "flier") else 0
        self.wave_target = wave.count + extra
        self.wave_kills = 0
        self.reaper_hits = 0
        self.reapettes_killed = 0
        self._reaper_prev_hp = 10
        self._reaper_prev_reapettes = set()
        self._enemy_prev_hp = {}
        self._fortress_alive_slots = set()
        self._patrol_alive_slots = set()
        self._wiz_prev_dx = None
        self._wiz_crossed_above = False
        self._wiz_safe_frames = 0

        if wave.world in ("world1", "world3"):
            self._clear_all_enemies()
            self._set_enemy_table(wave, False)

        # Step 1 clean frame so the PPU framebuffer reflects the freshly loaded arena (zero stale sprites).
        self.emulator.step((), 1)
        if wave.world in ("world1", "world3"):
            self.emulator._data.memory.assign(SCROLL_LOCK_ADDR, "|u1", SCROLL_LOCK_BIT)
        self._last_banner_frame = self.emulator.screen()

        if show_intro and self.intro_frames > 0:
            self.phase = "intro"
            self.phase_timer = self.intro_frames
        else:
            self._begin_fight()

    def _begin_fight(self) -> None:
        """Activate enemies for the current wave and begin live combat."""
        wave = self.current_wave
        self.phase = "fight"
        self.phase_timer = 0
        self._score_before = self._score()
        self._health_before = self._byte(HEALTH_ADDR)

        if wave.mode in ("ground_drip", "flier"):
            self._set_enemy_table(wave, True)
        elif wave.mode == "direct_patrol":
            self._set_enemy_table(wave, False)
            for slot, (y, kind, st, x, vx, hp) in zip(wave.slots, wave.direct_spawns):
                level._poke(self.emulator, slot, [y, kind, st, x, vx, 0, 0, hp])
                self._patrol_alive_slots.add(slot)
        elif wave.mode == "reaper":
            self._set_enemy_table(wave, False)
            # Spawn patrolling Reaper on bottom solid floor facing Pit (left).
            level._poke(self.emulator, REAPER_SLOT, [203, 0x69, 0x0A, 176, 0xFC, 0, 0, 10])
            level._poke(self.emulator, REAPER_SLOT + 8, [0] * 8)
            self._reaper_prev_hp = 10
        elif wave.mode == "fortress_kill":
            for slot in wave.trim_slots:
                level._poke(self.emulator, slot, EMPTY_OBJ_8)
            self._fortress_alive_slots = set(self._active_slots(wave.slots))
            self.wave_target = max(1, len(self._fortress_alive_slots))
        elif wave.mode == "eggplant_wizard":
            level._poke(self.emulator, 0x0760, EMPTY_OBJ_16)
            level._poke(self.emulator, 0x0778, EMPTY_OBJ_8)
            level._poke(self.emulator, WIZARD_SLOT + 0, [171])
            level._poke(self.emulator, WIZARD_SLOT + 3, [144])
            level._poke(self.emulator, 0x0798, EMPTY_OBJ_8)
            self._wiz_prev_dx = _wrap_dx(self._byte(PIT_X_ADDR), self._byte(WIZARD_SLOT + 3))
            self._wiz_crossed_above = False
            self._wiz_safe_frames = 0

    def _detect_hit(self) -> bool:
        """True if Pit took ANY hit: enemy contact, projectile, eggplant curse, or death state."""
        mem = self.emulator.memory()
        health = states._byte(mem, HEALTH_ADDR)
        iframes = states._byte(mem, PIT_IFRAMES_ADDR)
        cursed = states._byte(mem, CURSED_ADDR)
        status = states._byte(mem, PIT_STATUS_ADDR)
        if health < self._health_before:
            return True
        if iframes > 0:
            return True
        if cursed != 0:
            return True
        if status not in (0x80, 0x81):
            return True
        return False

    def _update_combat(self, ev: StepEvents) -> None:
        wave = self.current_wave
        mem = self.emulator.memory()

        # Keep vertical scroll strictly locked in World 1 / World 3.
        if wave.world in ("world1", "world3"):
            self.emulator._data.memory.assign(SCROLL_LOCK_ADDR, "|u1", SCROLL_LOCK_BIT)

        # 1. Check one-hit restart rule first (enemy, projectile, or eggplant).
        if self._detect_hit():
            ev.hit = True
            self.round_deaths += 1
            self.total_deaths += 1
            self._last_banner_frame = self.emulator.screen()
            if self.hit_frames > 0:
                self.phase = "hit"
                self.phase_timer = self.hit_frames
            else:
                self._load_current_wave(show_intro=True)
            return

        # 2. Track score increment (authentic NES kill signal for W1/W3 enemies & Reapettes)
        #    and live enemy HP drops (arrow hits on multi-HP enemies).
        score_now = self._score()
        score_killed = score_now != self._score_before
        self._score_before = score_now

        if wave.mode != "reaper":
            for slot in wave.slots:
                sy = states._byte(mem, slot)
                sk = states._byte(mem, slot + 1)
                shp = states._byte(mem, slot + 7)
                if sy not in (0, 248) and self._is_living_kind(sk, wave.alive_kinds):
                    prev_hp = self._enemy_prev_hp.get(slot)
                    if prev_hp is not None and shp < prev_hp <= 20:
                        ev.enemy_damage += prev_hp - shp
                    self._enemy_prev_hp[slot] = shp
                else:
                    self._enemy_prev_hp.pop(slot, None)

        # 3. Mode-specific wave rules.
        if wave.mode == "flier":
            if score_killed:
                self.wave_kills += 1
                ev.kills += 1
            remaining = max(0, self.wave_target - self.wave_kills)
            if remaining <= 0:
                self._finish_wave(ev)
                return
            # Trim newly spawned formations so ONLY the remaining unkilled fliers fly back in (and wipe stale OAM).
            active = self._active_slots(wave.slots, wave.alive_kinds)
            if len(active) > remaining:
                for extra_slot in active[remaining:]:
                    self._clear_enemy_slot(extra_slot)

        elif wave.mode == "ground_drip":
            if score_killed:
                self.wave_kills += 1
                ev.kills += 1
            remaining = max(0, self.wave_target - self.wave_kills)
            if remaining <= 0:
                self._finish_wave(ev)
                return
            # Keep ENEMY_TABLES enabled so living enemies NEVER freeze; trim excess newly spawned slots + OAM cleanly.
            if not self._spawner_enabled:
                self._set_enemy_table(wave, True)
            active = self._active_slots(wave.slots, wave.alive_kinds)
            if len(active) > remaining:
                for extra_slot in active[remaining:]:
                    self._clear_enemy_slot(extra_slot)

        elif wave.mode == "direct_patrol":
            still_alive = set(self._active_slots(wave.slots, wave.alive_kinds))
            died_now = self._patrol_alive_slots - still_alive
            if died_now:
                self.wave_kills += len(died_now)
                ev.kills += len(died_now)
                self._patrol_alive_slots = still_alive
            if self.wave_kills >= self.wave_target or not self._patrol_alive_slots:
                self._finish_wave(ev)
                return

        elif wave.mode == "reaper":
            # Track Reaper arrow hits via live HP at REAPER_SLOT + 7.
            reaper_y = states._byte(mem, REAPER_SLOT)
            reaper_k = states._byte(mem, REAPER_SLOT + 1)
            reaper_hp = states._byte(mem, REAPER_SLOT + 7)
            if reaper_y not in (0, 248) and (reaper_k & 0xF8) == 0x68:
                if reaper_hp < self._reaper_prev_hp:
                    delta = self._reaper_prev_hp - reaper_hp
                    self.reaper_hits += delta
                    ev.reaper_hits += delta
                    # Keep Reaper alive until BOTH conditions (2 arrow hits + 1 minion wave) are satisfied.
                    if reaper_hp < 8:
                        level._poke(self.emulator, REAPER_SLOT + 7, [10])
                        reaper_hp = 10
                    # If Pit shot him from behind and no Reapettes have spawned yet, face him toward Pit.
                    if not self._active_slots(REAPETTE_SLOTS, REAPETTE_ALIVE_KINDS):
                        dx = _wrap_dx(states._byte(mem, PIT_X_ADDR), states._byte(mem, REAPER_SLOT + 3))
                        face_st = 0x05 if dx >= 0 else 0x0A
                        level._poke(self.emulator, REAPER_SLOT + 2, [face_st])
                self._reaper_prev_hp = reaper_hp

            # Track Reapette kills via score changes or slot transition to heart (11/107) / death puff (>= 128).
            reapettes_now: set[int] = set()
            killed_reapettes = 0
            for slot in REAPETTE_SLOTS:
                ry = states._byte(mem, slot)
                rk = states._byte(mem, slot + 1)
                if ry not in (0, 248) and rk in REAPETTE_ALIVE_KINDS:
                    reapettes_now.add(slot)
                elif slot in self._reaper_prev_reapettes and (rk in (11, 107) or rk >= 128):
                    killed_reapettes += 1
            if killed_reapettes == 0 and score_killed and (self._reaper_prev_reapettes or reapettes_now):
                killed_reapettes = 1
            if killed_reapettes > 0:
                self.reapettes_killed += killed_reapettes
                ev.reapette_kills += killed_reapettes
                ev.kills += killed_reapettes
            self._reaper_prev_reapettes = reapettes_now

            # Special completion rule: 2 arrow hits on Reaper AND 1 full wave (4) of Reapettes killed -> he disappears!
            if self.reaper_hits >= wave.reaper_hits_needed and self.reapettes_killed >= self.wave_target:
                self._clear_enemy_slot(REAPER_SLOT, wide=True)
                self._clear_enemy_slot(0x0778)
                for slot in REAPETTE_SLOTS:
                    self._clear_enemy_slot(slot)
                self._finish_wave(ev)
                return

        elif wave.mode == "fortress_kill":
            for slot in wave.trim_slots:
                if states._byte(mem, slot) not in (0, 248):
                    self._clear_enemy_slot(slot)
            still_alive = set(self._active_slots(wave.slots, wave.alive_kinds))
            died_now = self._fortress_alive_slots - still_alive
            if died_now:
                self.wave_kills += len(died_now)
                ev.kills += len(died_now)
                self._fortress_alive_slots = still_alive
            if not self._fortress_alive_slots:
                self._finish_wave(ev)
                return

        elif wave.mode == "eggplant_wizard":
            # Keep second wizard slot cleanly empty without freezing active OAM.
            if states._byte(mem, 0x0760) not in (0, 248):
                self._clear_enemy_slot(0x0760, wide=True)
            if states._byte(mem, 0x0778) not in (0, 248):
                self._clear_enemy_slot(0x0778)
            wiz_y = states._byte(mem, WIZARD_SLOT + 0)
            wiz_k = states._byte(mem, WIZARD_SLOT + 1)
            # Clear once Pit defeats the Eggplant Wizard with arrows (enters dying puff 0x6A=106 or despawns).
            if wiz_y in (0, 248) or wiz_k not in wave.alive_kinds:
                self.wave_kills = 1
                ev.kills += 1
                self._clear_enemy_slot(0x0798)
                self._finish_wave(ev)
                return

    def _finish_wave(self, ev: StepEvents) -> None:
        wave = self.current_wave
        ev.wave_cleared = True
        self._set_enemy_table(wave, False)
        self._clear_all_enemies()
        self._last_banner_frame = self.emulator.screen()
        if self.clear_frames > 0:
            self.phase = "clear"
            self.phase_timer = self.clear_frames
        else:
            self._advance_round()

    def _advance_round(self) -> None:
        if not self.loop_waves and self.round_num >= len(self.waves):
            self.done_all_waves = True
            return
        self.start_round(self.round_num + 1, reset_deaths=True, show_intro=True)

    def step(self, buttons: tuple[str, ...] = (), frames: int = 1) -> StepEvents:
        """Advance the Wave Arena by `frames` NES frames with the given controller buttons."""
        agg = StepEvents(phase=self.phase, round_num=self.round_num, round_deaths=self.round_deaths, total_deaths=self.total_deaths)
        for _ in range(max(1, int(frames))):
            if self.phase == "intro":
                self.phase_timer -= 1
                if self.phase_timer <= 0:
                    self._begin_fight()
            elif self.phase == "hit":
                self.phase_timer -= 1
                if self.phase_timer <= 0:
                    self._load_current_wave(show_intro=True)
            elif self.phase == "clear":
                self.phase_timer -= 1
                if self.phase_timer <= 0:
                    self._advance_round()
            else:
                self.emulator.step(buttons, 1)
                self._update_combat(agg)

        agg.phase = self.phase
        agg.round_num = self.round_num
        agg.round_deaths = self.round_deaths
        agg.total_deaths = self.total_deaths
        return agg

    def status_hint(self) -> str:
        """Compact top-center progress hint for active combat."""
        wave = self.current_wave
        if wave.mode == "reaper":
            hits = min(self.reaper_hits, wave.reaper_hits_needed)
            mins = min(self.reapettes_killed, self.wave_target)
            return f"H{hits}/{wave.reaper_hits_needed} M{mins}/{self.wave_target}"
        if wave.mode == "eggplant_wizard":
            hp = self._byte(WIZARD_SLOT + 7)
            return f"HP {hp}"
        left = max(0, self.wave_target - self.wave_kills)
        return f"LEFT {left}"

    def render(self) -> np.ndarray:
        """Return the 224x240x3 RGB NES frame with authentic Kid Icarus HUD and wave banners."""
        wave = self.current_wave
        base = self._last_banner_frame if self.phase != "fight" and self._last_banner_frame is not None else self.emulator.screen()
        frame = ki_font.draw_hud(
            base,
            round_num=self.round_num,
            round_deaths=self.round_deaths,
            is_fortress=(wave.world == "fortress"),
            status_hint=self.status_hint() if self.phase == "fight" else "",
            rom=self.rom,
        )
        if self.phase == "intro":
            elapsed = self.intro_frames - self.phase_timer
            show_fight = elapsed >= min(INTRO_FIGHT_SPLIT, self.intro_frames // 2)
            frame = ki_font.draw_wave_banner(
                frame,
                self.round_num,
                wave.name,
                show_fight=show_fight,
                subtitle=wave.subtitle if show_fight else "",
                rom=self.rom,
            )
        elif self.phase == "hit":
            frame = ki_font.draw_flash_banner(frame, "HIT! RETRY", f"DEATHS: {self.round_deaths}", color=ki_font.COLOR_RED, rom=self.rom)
        elif self.phase == "clear":
            frame = ki_font.draw_flash_banner(frame, "WAVE CLEAR!", f"NEXT: ROUND {self.round_num + 1}", color=ki_font.COLOR_GOLD, rom=self.rom)
        return frame
