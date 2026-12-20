"""End-to-end tests for the Wave Arena single-screen combat training gym."""

import unittest

import numpy as np

from experiments.fake_levels import level
from experiments.wave_arena import WAVES, WaveArena, WaveArenaEnv, font as ki_font
from experiments.wave_arena.arena import (
    CURSED_ADDR,
    HEALTH_ADDR,
    PIT_X_ADDR,
    PIT_Y_ADDR,
    REAPER_SLOT,
    REAPETTE_SLOTS,
    WIZARD_SLOT,
)
from src import state as states


class WaveArenaTests(unittest.TestCase):
    def test_kid_icarus_rom_font_and_hud_render(self):
        glyphs = ki_font.load_font()
        for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz,.!- ":
            self.assertIn(ch, glyphs)
            self.assertEqual(glyphs[ch].shape, (8, 8))
            if ch != " ":
                self.assertTrue(glyphs[ch].any(), f"glyph {ch!r} should have pixels")

        blank = np.zeros((224, 240, 3), dtype=np.uint8)
        # Put dummy native HP pixels where top-left HUD lives and confirm draw_hud masks them.
        blank[17:24, 16:24] = (255, 0, 128)
        hud = ki_font.draw_hud(blank, round_num=3, round_deaths=7)
        # Top-left skull + deaths should be drawn; native HP bar below (y=21..24) should be masked black.
        self.assertTrue(hud[9:16, 11:19].any())
        self.assertFalse(hud[21:25, 16:24].any())
        # Top-right "ROUND 3" should have gold pixels.
        self.assertTrue(hud[8:17, 170:232].any())

        banner = ki_font.draw_wave_banner(hud, 1, "Shemum", show_fight=True)
        self.assertTrue(banner[76:112, 20:220].any())

    def test_arena_non_scrolling_wrap_and_floor_physics(self):
        with WaveArena(start_wave=1, intro_frames=0, hit_frames=0, clear_frames=0) as arena:
            # Disable enemies for pure arena physics test.
            arena._set_enemy_table(arena.current_wave, False)
            arena._clear_all_enemies()
            fd0 = arena._byte(0x00FD)
            d40 = arena._byte(0x04D1)

            # 1. Run perpetually right across the open side -> wraps seamlessly around x=255->0 without wall blocking.
            xs = []
            for _ in range(260):
                arena.emulator.step(("RIGHT",), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
                xs.append(arena._byte(PIT_X_ADDR))
            wraps_right = sum(1 for a, b in zip(xs, xs[1:]) if a - b > 128)
            self.assertGreaterEqual(wraps_right, 1, "Pit should wrap right perpetually with no side walls")

            # 2. Run perpetually left across the open side -> wraps seamlessly around x=0->255.
            xs_left = []
            for _ in range(260):
                arena.emulator.step(("LEFT",), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
                xs_left.append(arena._byte(PIT_X_ADDR))
            wraps_left = sum(1 for a, b in zip(xs_left, xs_left[1:]) if b - a > 128)
            self.assertGreaterEqual(wraps_left, 1, "Pit should wrap left perpetually with no side walls")

            # 3. Jump up onto tier-1 thin fall-through floor (row 10, cols 1..4 -> x=16..79), crouch-drop back down,
            #    and confirm screen NEVER scrolls vertically!
            arena.emulator._data.memory.assign(PIT_X_ADDR, "|u1", 40)
            arena.emulator._data.memory.assign(PIT_Y_ADDR, "|u1", 203)
            for _ in range(22):
                arena.emulator.step(("A",), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
            for _ in range(24):
                arena.emulator.step((), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
            y_on_thin = arena._byte(PIT_Y_ADDR)
            self.assertLess(y_on_thin, 175, f"Pit should land on the row-10 thin floor, got y={y_on_thin}")
            self.assertEqual(arena._byte(0x00FD), fd0, "Vertical scroll FD must remain locked")
            self.assertEqual(arena._byte(0x04D1), d40, "Screen counter 0x4D1 must remain locked")

            # Crouch-drop through the thin floor back to the firm bottom floor (row 13 -> y=203).
            for _ in range(35):
                arena.emulator.step(("DOWN",), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
            self.assertGreaterEqual(arena._byte(PIT_Y_ADDR), 198, "Pit should crouch-drop through thin floor to ground")

            # Try crouch-dropping on the solid firm floor -> Pit must stay on row 13, never fall off!
            for _ in range(30):
                arena.emulator.step(("DOWN",), 1)
                arena.emulator._data.memory.assign(0x005C, "|u1", 0x40)
            self.assertGreaterEqual(arena._byte(PIT_Y_ADDR), 198)
            self.assertLessEqual(arena._byte(PIT_Y_ADDR), 208)

    def test_all_waves_spawn_and_one_hit_restarts_wave(self):
        with WaveArena(start_wave=1, intro_frames=12, hit_frames=6, clear_frames=6) as arena:
            self.assertEqual(len(WAVES), 14)

            # Verify Wave 1 intro banner -> fight transition.
            self.assertEqual(arena.phase, "intro")
            img_intro = arena.render()
            self.assertEqual(img_intro.shape, (224, 240, 3))
            arena.step((), frames=12)
            self.assertEqual(arena.phase, "fight")

            # Verify every single wave in the 14-wave roster spawns active enemies in its slots.
            for wave_num in range(1, len(WAVES) + 1):
                arena.start_round(wave_num, reset_deaths=True, show_intro=False)
                spawned = False
                for _ in range(150):
                    # Keep Pit safe from accidental hits during spawn probe.
                    arena.emulator._data.memory.assign(HEALTH_ADDR, "|u1", 7)
                    arena.emulator._data.memory.assign(CURSED_ADDR, "|u1", 0)
                    arena.emulator._data.memory.assign(0x0728, "|u1", 0)
                    arena.emulator.step((), 1)
                    if arena._active_slots(arena.current_wave.slots):
                        spawned = True
                        break
                self.assertTrue(spawned, f"Wave {wave_num} ({arena.current_wave.name}) failed to spawn enemies")

            # Verify one-hit restart & death counter increment on Wave 2 (Monoeye).
            arena.start_round(2, reset_deaths=True, show_intro=False)
            self.assertEqual(arena.round_deaths, 0)
            # Simulate taking 1 HP damage from an enemy/projectile.
            arena.emulator._data.memory.assign(HEALTH_ADDR, "|u1", 6)
            ev = arena.step((), frames=1)
            self.assertTrue(ev.hit)
            self.assertEqual(arena.round_deaths, 1)
            self.assertEqual(arena.phase, "hit")
            # Advance past hit flash + intro -> restarts Wave 2 with deaths preserved at 1 and full HP.
            arena.step((), frames=6 + 12)
            self.assertEqual(arena.round_num, 2)
            self.assertEqual(arena.round_deaths, 1)
            self.assertEqual(arena.phase, "fight")
            self.assertEqual(arena._byte(HEALTH_ADDR), 7)

    def test_flier_remaining_count_trimming(self):
        """Wave 2 (Monoeye): after killing 2 of 4 fliers, a fresh formation is trimmed to only 2 returning fliers."""
        with WaveArena(start_wave=2, intro_frames=0, hit_frames=0, clear_frames=0) as arena:
            # Wait for initial formation of 4 Monoeyes to enter.
            for _ in range(180):
                arena.emulator._data.memory.assign(HEALTH_ADDR, "|u1", 7)
                arena.emulator._data.memory.assign(0x0728, "|u1", 0)
                arena.step((), frames=1)
                if len(arena._active_slots(arena.current_wave.slots)) == 4:
                    break
            self.assertEqual(len(arena._active_slots(arena.current_wave.slots)), 4)

            # Mark 2 fliers killed; next step trims active formation down to remaining=2 and wipes stale OAM ghosts!
            arena.wave_kills = 2
            arena.step((), frames=1)
            self.assertLessEqual(len(arena._active_slots(arena.current_wave.slots)), 2)
            # Confirm a dropped heart (kind=67) is NOT counted as a living Monoeye.
            level._poke(arena.emulator, 0x0760, [180, 67, 0, 100, 0, 0, 0, 1])
            self.assertNotIn(0x0760, arena._active_slots(arena.current_wave.slots))

    def test_timeout_resets_when_pit_shoots_enemy(self):
        """Timeout counter resets to 0 whenever Pit lands an arrow hit or kill on an enemy."""
        env = WaveArenaEnv(start_wave=3, single_wave=True, max_steps=10, hard_max_steps=50, intro_frames=0)
        try:
            env.reset(seed=10)
            for _ in range(6):
                _, _, term, trunc, info = env.step(0)
                self.assertFalse(trunc)
            self.assertEqual(info["steps_since_shot"], 6)
            # Simulate Pit landing an arrow hit on Nettler slot 0x0760 (HP 2 -> 1).
            level._poke(env.arena.emulator, 0x0760 + 7, [1])
            _, _, term, trunc, info = env.step(0)
            self.assertGreaterEqual(info["events"].enemy_damage, 1)
            self.assertTrue(info["events"].shot_enemy)
            self.assertEqual(info["steps_since_shot"], 0)
            self.assertFalse(trunc)
        finally:
            env.close()

    def test_reaper_special_case(self):
        """Wave 6 (Reaper): requires 2 arrow hits on Reaper AND 4 Reapette kills, then Reaper disappears & clears."""
        with WaveArena(start_wave=6, intro_frames=0, hit_frames=0, clear_frames=0) as arena:
            self.assertEqual(arena.current_wave.name, "Reaper")
            # Simulate 2 arrow hits via Reaper HP drops (10 -> 9 -> 8).
            level._poke(arena.emulator, REAPER_SLOT + 7, [9])
            ev1 = arena.step((), frames=1)
            self.assertEqual(ev1.reaper_hits, 1)
            self.assertFalse(ev1.wave_cleared)

            level._poke(arena.emulator, REAPER_SLOT + 7, [8])
            ev2 = arena.step((), frames=1)
            self.assertEqual(ev2.reaper_hits, 1)
            self.assertEqual(arena.reaper_hits, 2)
            # Still needs 1 wave (4) of Reapette minions killed before disappearing!
            self.assertFalse(ev2.wave_cleared)
            self.assertEqual(arena.round_num, 6)

            # Simulate killing a wave of 4 Reapettes -> Reaper disappears and advances to Round 7!
            arena.reapettes_killed = 3
            arena._reaper_prev_reapettes = {REAPETTE_SLOTS[0]}
            level._poke(arena.emulator, REAPETTE_SLOTS[0], [80, 107, 0, 100, 0, 0, 0, 0])
            ev3 = arena.step((), frames=1)
            self.assertTrue(ev3.wave_cleared)
            self.assertEqual(arena.round_num, 7)

    def test_eggplant_wizard_special_case(self):
        """Wave 14 (Eggplant Wizard): eggplant hit restarts wave; arrow hits track damage and killing him clears wave."""
        with WaveArena(start_wave=14, intro_frames=0, hit_frames=0, clear_frames=0) as arena:
            self.assertEqual(arena.current_wave.name, "Eggplant Wizard")
            self.assertEqual(arena.round_deaths, 0)

            # 1. Getting turned into an eggplant increments skull deaths and restarts Wave 14.
            arena.emulator._data.memory.assign(CURSED_ADDR, "|u1", 1)
            ev_curse = arena.step((), frames=1)
            self.assertTrue(ev_curse.hit)
            self.assertEqual(arena.round_deaths, 1)
            self.assertEqual(arena.round_num, 14)
            self.assertEqual(arena._byte(CURSED_ADDR), 0)

            # 2. Jumping over him does NOT clear Wave 14 (kill-only rule).
            wiz_x = arena._byte(WIZARD_SLOT + 3)
            wiz_y = arena._byte(WIZARD_SLOT + 0)
            arena.emulator._data.memory.assign(PIT_X_ADDR, "|u1", (wiz_x - 8) % 256)
            arena.emulator._data.memory.assign(PIT_Y_ADDR, "|u1", wiz_y - 24)
            arena.step((), frames=1)
            arena.emulator._data.memory.assign(PIT_X_ADDR, "|u1", (wiz_x + 12) % 256)
            arena.emulator._data.memory.assign(PIT_Y_ADDR, "|u1", wiz_y - 24)
            level._poke(arena.emulator, 0x0798, [0xF8, 0, 0, 0, 0, 0, 0, 0])
            ev_jump = arena.step((), frames=1)
            self.assertFalse(ev_jump.wave_cleared)

            # 3. Shooting him with arrows tracks damage, and defeating him (kind 106 dying puff) clears Wave 14!
            arena.start_round(14, reset_deaths=True, show_intro=False)
            arena.step((), frames=1)  # seed _enemy_prev_hp
            level._poke(arena.emulator, WIZARD_SLOT + 7, [9])
            ev_dmg = arena.step((), frames=1)
            self.assertEqual(ev_dmg.enemy_damage, 1)
            self.assertTrue(ev_dmg.shot_enemy)
            self.assertFalse(ev_dmg.wave_cleared)

            level._poke(arena.emulator, WIZARD_SLOT + 1, [106])
            ev_kill = arena.step((), frames=1)
            self.assertEqual(ev_kill.kills, 1)
            self.assertTrue(ev_kill.wave_cleared)

    def test_gymnasium_env_obs_v5_compatibility(self):
        env = WaveArenaEnv(start_wave=1, single_wave=True, max_steps=20)
        try:
            obs, info = env.reset(seed=42)
            self.assertEqual(obs["map"].shape, (16, 18, 16))
            self.assertEqual(obs["numbers"].shape, (22,))
            self.assertEqual(obs["entities"].shape, (12, 17))
            self.assertEqual(info["round_num"], 1)
            for _ in range(5):
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                self.assertTrue(env.observation_space.contains(obs))
                self.assertIsInstance(reward, float)
                if terminated or truncated:
                    break
        finally:
            env.close()


class TestGymWaveIntegration(unittest.TestCase):
    """Verify wave.share integration inside GymEnv (obs_v5 + clean_v2 + backwards compatibility)."""

    def _base_config(self, **overrides):
        import copy
        from pathlib import Path
        import yaml

        cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg = copy.deepcopy(cfg)
        cfg["view"]["style"] = "map"
        cfg["view"]["obs_version"] = 5
        cfg["buttons"] = "clean_v2"
        cfg["pool"] = "sample"
        cfg["kinds"] = {"flat": 1}
        for k, v in overrides.items():
            cfg[k] = v
        return cfg

    def test_wave_share_disabled_has_zero_overhead(self):
        from experiments.train_gym.env import GymEnv

        cfg = self._base_config()
        cfg["wave"]["share"] = 0.0
        env = GymEnv(cfg)
        try:
            obs, _ = env.reset(seed=7)
            self.assertFalse(env.wave_mode)
            self.assertIsNone(env._wave_env)
            self.assertTrue(env.observation_space.contains(obs))
        finally:
            env.close()

    def test_wave_share_rejects_non_v5_config(self):
        from experiments.train_gym.env import GymEnv

        cfg = self._base_config()
        cfg["view"]["obs_version"] = 4
        cfg["wave"]["share"] = 0.2
        with self.assertRaises(ValueError):
            GymEnv(cfg)

    def test_wave_share_steps_and_logs_summary(self):
        from experiments.train_gym.env import GymEnv
        from experiments.train_gym.train import ATTEMPT_COLUMNS

        cfg = self._base_config()
        cfg["wave"]["share"] = 1.0
        cfg["wave"]["max_steps"] = 3
        cfg["wave"]["in_room_flag"] = False
        env = GymEnv(cfg)
        try:
            for wnum in (1, 8, 14):
                obs, _ = env.reset(seed=10 + wnum, options={"wave_num": wnum})
                self.assertTrue(env.wave_mode)
                self.assertTrue(env.observation_space.contains(obs))
                # in_room_flag=False keeps scalar index 9 (in_room) at -1.0 for main-stage transfer.
                self.assertEqual(float(obs["numbers"][9]), -1.0)
                summary = None
                for _ in range(5):
                    obs, reward, terminated, truncated, info = env.step(0)
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertIsInstance(reward, float)
                    if terminated or truncated:
                        summary = info.get("episode_summary")
                        break
                self.assertIsNotNone(summary, f"expected episode_summary for wave {wnum}")
                self.assertEqual(summary["kind"], "wave-arena")
                self.assertEqual(summary["seed"], wnum)
                self.assertEqual(summary["battle"], 4)
                for col in ATTEMPT_COLUMNS[1:]:
                    self.assertIn(col, summary)
            # Verify switching back from Fortress wave to a standard climb on the shared emulator.
            obs, _ = env.reset(seed=99, options={"wave": False})
            self.assertFalse(env.wave_mode)
            self.assertTrue(env.observation_space.contains(obs))
            obs, reward, _, _, _ = env.step(0)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertIsInstance(reward, float)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
