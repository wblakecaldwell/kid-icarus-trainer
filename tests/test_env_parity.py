"""Minimal Effective Ratchet safeguards:
1. src/ never imports from experiments/.
2. Historical checkpoints (034@30, 041@210) remain loadable and playable on Stage 1 & Stage 2.
3. Every entry in experiments/ledger.jsonl records hypothesis, finding, seed, commit, and metrics.
"""

import ast
import json
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
LEDGER = REPO / "experiments" / "ledger.jsonl"
REQUIRED_LEDGER_KEYS = {
    "run_id",
    "copy",
    "timestamp",
    "git_commit",
    "seed",
    "hypothesis",
    "finding",
    "metrics",
}


def src_imports_experiments():
    """Return any file in src/ that imports from experiments/."""
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "experiments" or alias.name.startswith("experiments."):
                        bad.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "experiments" or mod.startswith("experiments."):
                    bad.append(f"{path.name}: from {mod} import ...")
    return bad


def ledger_problems(lines):
    """Validate JSONL rows for required timeline/reproducibility fields."""
    problems = []
    for idx, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            problems.append(f"line {idx}: invalid JSON ({exc})")
            continue
        missing = REQUIRED_LEDGER_KEYS - set(row.keys())
        if missing:
            problems.append(f"line {idx}: missing keys {sorted(missing)}")
        for text_key in ("hypothesis", "finding"):
            if text_key in row and (not isinstance(row[text_key], str) or not row[text_key].strip()):
                problems.append(f"line {idx}: '{text_key}' must be a non-empty string")
    return problems


class TestFoundationIsolation(unittest.TestCase):
    def test_src_never_imports_experiments(self):
        self.assertEqual(src_imports_experiments(), [])


class TestLedgerSafeguard(unittest.TestCase):
    def test_valid_ledger_row_passes(self):
        good = json.dumps({
            "run_id": "034-slow_hit_cost_2",
            "copy": "model_at_30_minutes",
            "timestamp": "2026-12-07T00:00:00Z",
            "git_commit": "cb7fdf4",
            "seed": 100,
            "hypothesis": "Test hypothesis.",
            "finding": "Test finding.",
            "metrics": {},
        })
        self.assertEqual(ledger_problems([good]), [])

    def test_missing_hypothesis_fails(self):
        bad = json.dumps({
            "run_id": "034-slow_hit_cost_2",
            "copy": "model_at_30_minutes",
            "timestamp": "2026-12-07T00:00:00Z",
            "git_commit": "cb7fdf4",
            "seed": 100,
            "hypothesis": "",
            "finding": "Found something.",
            "metrics": {},
        })
        self.assertTrue(ledger_problems([bad]))

    def test_repo_ledger_is_valid(self):
        if LEDGER.exists():
            self.assertEqual(ledger_problems(LEDGER.read_text(encoding="utf-8").splitlines()), [])


class TestHistoricalModelCompatibility(unittest.TestCase):
    """Ensure older saved models still load and step cleanly on Stage 1 and Stage 2."""

    HISTORICAL = [
        ("034-slow_hit_cost_2", "model_at_30_minutes"),
        ("041-low_health", "model_at_210_minutes"),
    ]

    def test_historical_models_load_and_step(self):
        from stable_baselines3 import PPO
        from experiments.play_real import stage_env

        for run_name, copy_name in self.HISTORICAL:
            run_dir = REPO / "experiments" / "train_gym" / "runs" / run_name
            model_path = run_dir / f"{copy_name}.zip"
            if not model_path.exists():
                continue
            saved = yaml.safe_load((run_dir / "config.yaml").read_text())
            model = PPO.load(model_path, device="cpu")
            for stage in (1, 2):
                cfg = dict(saved, judge_stage=stage)
                env, _ = stage_env(cfg)
                try:
                    obs, _ = env.reset(seed=100)
                    action, _ = model.predict(obs, deterministic=True)
                    obs2, _, _, _, _ = env.step(action)
                    self.assertEqual(obs.keys(), obs2.keys())
                finally:
                    env.close()


class TestSideRoomObservationParity(unittest.TestCase):
    """Entering a real side room must expose both room blocks and active enemies (not blank zeros)."""

    def test_real_side_room_shows_blocks_and_enemies(self):
        from experiments.play_real import stage_env
        from experiments.fake_levels import gym_maker, level as levels, nose_room
        from src import state as states

        cfg = {
            "view": {"style": "map", "enemies": True, "enemy_kinds": 2, "start_door": "solid"},
            "frames_seen": 3,
            "buttons": "full",
            "frames_per_step": 4,
            "judge_stage": 1,
        }
        env, _ = stage_env(cfg)
        try:
            from src.emulator import Emulator
            env.emulator.close()
            env.emulator = Emulator()
            env.plain_step = env.emulator.step
            levels.to_layout(env.emulator)
            levels.install(env.emulator, gym_maker.to_screens(gym_maker.make_level("flat", 0)), keep_exit=False)
            levels._poke(env.emulator, nose_room.DOOR_LIST, bytes([0, 0, nose_room.DOOR_WHERE, nose_room.ROOM, 0xFF]))
            levels._poke(env.emulator, levels.DOORS, nose_room.DOOR_LIST.to_bytes(2, "little"))
            env.emulator.step((), levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES)
            env._begin()
            entered = False
            saw_blocks = False
            saw_enemies = False
            for _ in range(90):
                in_room = int(env.emulator.memory()[0][0x3B]) != 0
                action = [1, 0, 0, 0] if not in_room else [0, 0, 0, 0]  # LEFT into door, then idle
                obs, _, done, stopped, _ = env.step(action)
                if int(env.emulator.memory()[0][0x3B]) != 0 and env.reading.status == states.PLAYING:
                    entered = True
                    if obs["map"][0].sum() > 20 and obs["map"][2].sum() >= 1:
                        saw_blocks = True
                    if obs["enemies"].sum() > 0:
                        saw_enemies = True
                    if saw_blocks and saw_enemies:
                        break
                if done or stopped:
                    break
            self.assertTrue(entered, "failed to enter side room during parity test")
            self.assertTrue(saw_blocks, "real side room map was blank (missing solid walls/door)")
            self.assertTrue(saw_enemies, "real side room enemy radar was blank")
        finally:
            env.close()

    def test_side_room_exit_restores_main_stage_observation(self):
        """Exiting a side room must switch back to main-stage blocks even though RAM 0x3B retains the room ID."""
        from experiments.play_real import stage_env
        from experiments.fake_levels import gym_maker, level as levels, nose_room
        from src import state as states
        from src.emulator import Emulator

        cfg = {
            "view": {"style": "map", "obs_version": 2, "enemies": False, "enemy_kinds": 2, "start_door": "solid"},
            "frames_seen": 3,
            "buttons": "clean",
            "frames_per_step": 4,
            "judge_stage": 1,
        }
        env, _ = stage_env(cfg)
        try:
            env.emulator.close()
            env.emulator = Emulator()
            env.plain_step = env.emulator.step
            levels.to_layout(env.emulator)
            levels.install(env.emulator, gym_maker.to_screens(gym_maker.make_level("flat", 0)), keep_exit=False)
            levels._poke(env.emulator, nose_room.DOOR_LIST, bytes([0, 0, nose_room.DOOR_WHERE, nose_room.ROOM, 0xFF]))
            levels._poke(env.emulator, levels.DOORS, nose_room.DOOR_LIST.to_bytes(2, "little"))
            env.emulator.step((), levels.PLAY_BEGINS - levels.LAYOUT_ARRIVES)
            env._begin()
            entered = False
            exited = False
            for _ in range(180):
                mem0 = env.emulator.memory()[0]
                ptr = int(mem0[0x49]) | (int(mem0[0x4A]) << 8)
                in_room = 0x77C5 <= ptr < 0x7FF0
                # Action 1 = LEFT (enter door), Action 2 = RIGHT (exit door once inside)
                action = 2 if in_room else 1
                obs, _, done, stopped, _ = env.step(action)
                if in_room and env.reading.status == states.PLAYING:
                    entered = True
                    self.assertEqual(obs["numbers"][9], 1.0)
                elif entered and not in_room and env.reading.status == states.PLAYING:
                    exited = True
                    self.assertEqual(obs["numbers"][9], -1.0)
                    self.assertIsNone(env.away_from)
                    break
                if done or stopped:
                    break
            self.assertTrue(entered, "failed to enter side room")
            self.assertTrue(exited, "failed to exit side room back to main stage")
        finally:
            env.close()


class TestObsV2AndMapV2(unittest.TestCase):
    """Verify obs_version 2, clean discrete actions, and compact MapExtractorV2 across gym and real stages."""

    def test_v2_gym_and_real_observation_parity_and_compact_network(self):
        import torch
        from stable_baselines3 import PPO
        from experiments.play_real import stage_env
        from experiments.train_gym.env import GymEnv
        from experiments.train_gym.map_network import MapExtractorV2

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 2, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"flat": 1}

        genv = GymEnv(cfg)
        try:
            gobs, _ = genv.reset(seed=0)
            self.assertEqual(gobs["map"].shape, (10, 18, 16))
            self.assertEqual(gobs["numbers"].shape, (10,))
            self.assertEqual(gobs["entities"].shape, (12, 7))
            self.assertEqual(genv.action_space.n, 19)

            model = PPO("MultiInputPolicy", genv, device="cpu", policy_kwargs={"features_extractor_class": MapExtractorV2})
            n_params = sum(p.numel() for p in model.policy.parameters())
            self.assertLess(n_params, 600_000, f"MapExtractorV2 should stay compact (<600K params), got {n_params}")
            act, _ = model.predict(gobs, deterministic=True)
            gobs2, _, _, _, _ = genv.step(act)
            self.assertEqual(gobs2["map"].shape, (10, 18, 16))
        finally:
            genv.close()

        for stage in (1, 2):
            renv, _ = stage_env(dict(cfg, judge_stage=stage))
            try:
                robs, _ = renv.reset(seed=100)
                self.assertEqual(robs["map"].shape, (10, 18, 16))
                self.assertEqual(robs["numbers"].shape, (10,))
                self.assertEqual(robs["entities"].shape, (12, 7))
                act, _ = model.predict(robs, deterministic=True)
                robs2, _, _, _, _ = renv.step(act)
                self.assertEqual(robs2["map"].shape, (10, 18, 16))
            finally:
                renv.close()


class TestGymSafetyAndDecoyDoors(unittest.TestCase):
    """Verify enemies.lowest_health and procedural decoy_doors in GymEnv."""

    def test_enemy_climb_randomized_low_health_and_decoy_doors(self):
        from experiments.train_gym.env import GymEnv
        from experiments.train_screen import block_map

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 2, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"long-jumps": 1}
        cfg["starts"] = {"true_start_share": 1.0, "settle_frames": 20}
        cfg["enemies"] = {"share": 1.0, "lowest_health": 2}
        cfg["decoy_doors"] = {"share": 1.0, "max_count": 2, "penalty": 0.5}

        env = GymEnv(cfg)
        try:
            healths = set()
            saw_decoys = False
            for seed in range(12):
                obs, _ = env.reset(seed=seed)
                hp = env.reading.health
                self.assertGreaterEqual(hp, 2)
                self.assertLessEqual(hp, 7)
                self.assertEqual(env.pay.health_lost, 0)
                healths.add(hp)
                if env.decoy_doors:
                    saw_decoys = True
                    self.assertLessEqual(len(env.decoy_doors), 2)
                    exit_row = env.level.platforms[-1].row
                    for (r_bot, col), (r_top, col2) in env.decoy_doors:
                        self.assertEqual(col, col2)
                        self.assertLess(r_top, exit_row)
                        self.assertEqual(env.blocks[r_bot, col], block_map.DOOR)
                        self.assertEqual(env.blocks[r_top, col], block_map.DOOR)
                # Ensure stepping works cleanly with decoy_doors enabled.
                obs2, _, _, _, _ = env.step(0)
                self.assertEqual(obs.keys(), obs2.keys())
            self.assertTrue(any(h < 7 for h in healths), f"expected randomized health < 7, got {sorted(healths)}")
            self.assertTrue(saw_decoys, "expected at least one episode with procedural decoy doors")
        finally:
            env.close()

    def test_upper_level_generation_and_heavy_enemy_share(self):
        from experiments.fake_levels import gym_maker
        from experiments.train_gym.env import GymEnv

        lvl = gym_maker.make_level("upper", 1)
        self.assertEqual(lvl.screens, 3)
        self.assertGreaterEqual(len(lvl.floors), 8)
        self.assertGreaterEqual(lvl.platforms[-1].row, 28)

        elvl = gym_maker.make_level("endurance", 1)
        self.assertEqual(elvl.screens, 4)
        self.assertGreaterEqual(len(elvl.floors), 12)
        self.assertGreaterEqual(elvl.platforms[-1].row, 44)

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 2, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"flat": 1}
        cfg["enemies"] = {"share": 1.0, "lowest_health": 3, "heavy_share": 0.5, "heavy_sources": [5, 7, 13, 22, 25, 40], "swarm_share": 0.5}
        env = GymEnv(cfg)
        try:
            obs, _ = env.reset(seed=0)
            self.assertGreaterEqual(env.reading.health, 3)
            obs2, _, _, _, _ = env.step(0)
            self.assertEqual(obs.keys(), obs2.keys())
        finally:
            env.close()


class TestObsV3WrapFixPaySwarmAndMarathon(unittest.TestCase):
    """Verify obs_version 3, lossless v2->v3 widening, wrap-velocity fix, door_hp_bonus, swarm focus, HP ranges, and marathon."""

    def test_horizontal_screen_wrap_velocity_fix(self):
        import numpy as np
        from experiments.train_screen import block_map, enemy_list

        # Enemy moves +4 px across the 256px horizontal wrap seam (+126 -> -126) and -2 px (-127 -> +127).
        before = {0x760: (17, 126, 0), 0x768: (65, -127, 16)}
        now = {0x760: (17, -126, 0), 0x768: (65, 127, 16)}
        stats = {0x760: (0.25, 0.1), 0x768: (0.5, 1.0)}

        e2 = enemy_list.entities_v2(now, before)
        e3 = enemy_list.entities_v3(now, before, stats)
        self.assertEqual(e2.shape, (12, 7))
        self.assertEqual(e3.shape, (12, 9))
        # Closest first: across=-126 (|126|) before across=+127 (|127|).
        self.assertAlmostEqual(float(e2[0, 3]), 0.5, places=5)
        self.assertAlmostEqual(float(e2[1, 3]), -0.25, places=5)
        self.assertTrue(np.allclose(e3[:, :7], e2))
        self.assertAlmostEqual(float(e3[0, 7]), 0.25, places=5)
        self.assertAlmostEqual(float(e3[0, 8]), 0.1, places=5)

        base = np.zeros((5, block_map.MAP_ROWS, block_map.COLUMNS), np.uint8)
        m2 = block_map.layers_v2(base, now, before, [])
        m3 = block_map.layers_v3(base, now, before, [], stats)
        self.assertEqual(m2.shape, (10, 18, 16))
        self.assertEqual(m3.shape, (12, 18, 16))
        col0 = int(round(block_map.PIT_COLUMN + (-126) / block_map.BLOCK)) % block_map.COLUMNS
        col1 = int(round(block_map.PIT_COLUMN + 127 / block_map.BLOCK)) % block_map.COLUMNS
        self.assertAlmostEqual(float(m2[6, block_map.PIT_ROW, col0]), 0.5, places=5)
        self.assertAlmostEqual(float(m2[6, block_map.PIT_ROW + 1, col1]), -0.25, places=5)
        self.assertTrue(np.allclose(m3[:10], m2))
        self.assertAlmostEqual(float(m3[10, block_map.PIT_ROW, col0]), 0.25, places=5)
        self.assertAlmostEqual(float(m3[11, block_map.PIT_ROW, col0]), 0.1, places=5)
        self.assertAlmostEqual(float(m3[10, block_map.PIT_ROW + 1, col1]), 0.5, places=5)
        self.assertAlmostEqual(float(m3[11, block_map.PIT_ROW + 1, col1]), 1.0, places=5)

    def test_obs_v3_parity_and_lossless_v2_to_v3_widening(self):
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from experiments.play_real import stage_env
        from experiments.record_video import map_picture
        from experiments.train_gym.env import GymEnv
        from experiments.train_gym.map_network import MapExtractorV2
        from experiments.train_gym.train import widen, widening

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["kinds"] = {"flat": 1}
        cfg["view"] = {"style": "map", "obs_version": 3, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["nose_room"] = dict(cfg["nose_room"], share=0.0)

        genv = GymEnv(cfg)
        try:
            gobs, _ = genv.reset(seed=0, options={"nose_room": True})
            self.assertEqual(gobs["map"].shape, (12, 18, 16))
            self.assertEqual(gobs["numbers"].shape, (10,))
            self.assertEqual(gobs["entities"].shape, (12, 9))
            # Noses in nose room deal 2 dmg (0.5) and start with 10 HP (1.0).
            active = gobs["entities"][gobs["entities"][:, 0] > 0.5]
            self.assertGreaterEqual(len(active), 1)
            self.assertAlmostEqual(float(active[0, 7]), 0.5, places=4)
            self.assertAlmostEqual(float(active[0, 8]), 1.0, places=4)
            # Video renderer handles obs_version=3 cleanly.
            pic = map_picture(gobs)
            self.assertEqual(pic.ndim, 3)

            model_v3 = PPO("MultiInputPolicy", genv, device="cpu", policy_kwargs={"features_extractor_class": MapExtractorV2})
            n_params = sum(p.numel() for p in model_v3.policy.parameters())
            self.assertLess(n_params, 600_000)

            src_v2 = REPO / "experiments" / "train_gym" / "runs" / "057-v2_swarm_steps" / "model.zip"
            if src_v2.exists():
                self.assertTrue(widening(src_v2, genv))
                saved_v2 = PPO.load(src_v2, device="cpu")
                widen(model_v3, saved_v2)

                # Verify exact policy & value equivalence on the same observation (with non-zero dmg & HP in new v3 channels).
                obs_v2 = {"map": gobs["map"][:10], "numbers": gobs["numbers"], "entities": gobs["entities"][:, :7]}
                with torch.no_grad():
                    t_v2, _ = saved_v2.policy.obs_to_tensor(obs_v2)
                    t_v3, _ = model_v3.policy.obs_to_tensor(gobs)
                    d_v2 = saved_v2.policy.get_distribution(t_v2).distribution.logits
                    d_v3 = model_v3.policy.get_distribution(t_v3).distribution.logits
                    val_v2 = saved_v2.policy.predict_values(t_v2)
                    val_v3 = model_v3.policy.predict_values(t_v3)
                self.assertLess(float((d_v2 - d_v3).abs().max()), 1e-5)
                self.assertLess(float((val_v2 - val_v3).abs().max()), 1e-5)
        finally:
            genv.close()

        for stage in (1, 2):
            renv, _ = stage_env(dict(cfg, judge_stage=stage))
            try:
                robs, _ = renv.reset(seed=100)
                self.assertEqual(robs["map"].shape, (12, 18, 16))
                self.assertEqual(robs["entities"].shape, (12, 9))
                act, _ = model_v3.predict(robs, deterministic=True)
                robs2, _, _, _, _ = renv.step(act)
                self.assertEqual(robs2["map"].shape, (12, 18, 16))
            finally:
                renv.close()

    def test_pay_door_hp_bonus(self):
        from experiments.fake_levels import gym_maker
        from experiments.train_gym.pay import DOOR, Pay
        from src import state as states

        lvl = gym_maker.make_level("flat", 0)
        start = states.GameState(health=7, x=34, y=170, height=0, status=states.PLAYING, stage=0)
        cleared = states.GameState(health=7, x=215, y=162, height=240, status=states.PLAYING, stage=1)

        # Default (door_hp_bonus omitted / 0.0) unchanged.
        p0 = Pay(lvl, {"door": 5.0, "per_platform": 1.0, "per_health_point_lost": 2.1, "full_health": 7}, start)
        self.assertAlmostEqual(p0.after(cleared), 5.0)
        self.assertEqual(p0.ended, DOOR)

        # HP-scaled bonus: full HP (7/7) -> +3.5; low HP (2/7) -> +1.0.
        p_full = Pay(lvl, {"door": 5.0, "door_hp_bonus": 3.5, "per_platform": 1.0, "per_health_point_lost": 2.1, "full_health": 7}, start)
        self.assertAlmostEqual(p_full.after(cleared), 8.5, places=5)

        low_before = states.GameState(health=2, x=200, y=162, height=240, status=states.PLAYING, stage=0)
        p_low = Pay(lvl, {"door": 5.0, "door_hp_bonus": 3.5, "per_platform": 1.0, "per_health_point_lost": 2.1, "full_health": 7}, low_before)
        self.assertAlmostEqual(p_low.after(cleared), 6.0, places=5)

        # Flawless-climb no-hit bonus: paid when health_lost == 0, forfeited after any hit.
        p_clean = Pay(lvl, {"door": 5.0, "door_hp_bonus": 3.5, "door_no_hit_bonus": 5.0, "per_platform": 1.0, "per_health_point_lost": 2.1, "full_health": 7}, start)
        self.assertAlmostEqual(p_clean.after(cleared), 13.5, places=5)

        p_hit = Pay(lvl, {"door": 5.0, "door_hp_bonus": 3.5, "door_no_hit_bonus": 5.0, "per_platform": 1.0, "per_health_point_lost": 2.1, "full_health": 7}, start)
        hurt = states.GameState(health=6, x=100, y=170, height=120, status=states.PLAYING, stage=0)
        p_hit.after(hurt)
        self.assertAlmostEqual(p_hit.after(cleared), 5.0 + 3.5 * (6.0 / 7.0), places=5)

    def test_swarm_focus_pairs_and_short_vs_long_hp_ranges(self):
        from experiments.fake_levels import level as levels
        from experiments.train_gym.env import GymEnv

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1+composite-3"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 3, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"flat": 1, "endurance": 1}
        cfg["starts"] = {"true_start_share": 1.0, "settle_frames": 20}
        cfg["enemies"] = {
            "share": 1.0,
            "lowest_health": 2,
            "short_climb_max_screens": 2,
            "short_climb_health_range": [1, 4],
            "swarm_share": 1.0,
            "swarm_focus_share": 1.0,
        }
        env = GymEnv(cfg)
        try:
            short_hps, long_hps = set(), set()
            valid_pairs = {(8, 2), (10, 2), (8, 13), (10, 13), (13, 2)}
            for s in range(16):
                env.reset(seed=s, options={"kind": "flat", "start": 0, "enemies": True})
                short_hps.add(env.reading.health)
                t0 = levels._peek(env.emulator, levels.ENEMY_TABLES[0], env.level.screens)
                t2 = levels._peek(env.emulator, levels.ENEMY_TABLES[2], env.level.screens)
                for a, b in zip(t0, t2):
                    self.assertIn((a, b), valid_pairs)
            for s in range(16):
                env.reset(seed=100 + s, options={"kind": "endurance", "start": 0, "enemies": True})
                long_hps.add(env.reading.health)
            self.assertTrue(all(1 <= h <= 4 for h in short_hps), f"short climb HPs out of [1, 4]: {sorted(short_hps)}")
            self.assertTrue(all(2 <= h <= 7 for h in long_hps), f"long climb HPs out of [2, 7]: {sorted(long_hps)}")
            self.assertTrue(any(h >= 5 for h in long_hps), f"expected long climb HP >= 5, got {sorted(long_hps)}")
        finally:
            env.close()

    def test_marathon_level_generation_and_install(self):
        from experiments.fake_levels import gym_maker, level as levels
        from src.emulator import Emulator

        screens_seen = set()
        emu = Emulator()
        try:
            levels.to_layout(emu)
            layout = emu.save()
            for seed in range(12):
                lvl = gym_maker.make_level("marathon", seed)
                self.assertIn(lvl.screens, (5, 6))
                screens_seen.add(lvl.screens)
                self.assertGreaterEqual(lvl.platforms[-1].row, (lvl.screens - 1) * levels.ROWS + 1)
                self.assertGreaterEqual(len(lvl.floors), 16 if lvl.screens == 5 else 20)
                emu.load(layout)
                levels.install(emu, gym_maker.to_screens(lvl), keep_exit=False)
            self.assertEqual(screens_seen, {5, 6})

            p_screens = set()
            for seed in range(10):
                plvl = gym_maker.make_level("pillars", seed)
                self.assertIn(plvl.screens, (3, 4))
                p_screens.add(plvl.screens)
                emu.load(layout)
                levels.install(emu, gym_maker.to_screens(plvl), keep_exit=False)
            self.assertEqual(p_screens, {3, 4})
        finally:
            emu.close()

    def test_stage_pickup_vision_and_gym_chalice_heal_reward(self):
        from experiments.train_gym.env import GymEnv
        from experiments.train_screen import block_map, enemy_list
        from src import state as states

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 3, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"flat": 1}
        cfg["starts"] = {"true_start_share": 1.0, "settle_frames": 20}
        cfg["enemies"] = {"share": 1.0, "lowest_health": 3}
        cfg["pickups"] = {"share": 0.0, "chalice_share": 1.0, "per_pickup": 2.0, "per_hp_healed": 0.8}
        env = GymEnv(cfg)
        try:
            obs, _ = env.reset(seed=0, options={"kind": "flat", "start": 0, "enemies": True})
            env.emulator._data.memory.assign(states.constant("address_health"), "|u1", 3)
            env.reading = states.read(env.emulator)
            env.pay.before = env.reading
            ram0 = enemy_list.ram(env.emulator)
            pit_y, pit_x = int(ram0[0x720]), int(ram0[0x723])
            # Place a Health Chalice 16px right of Pit and verify obs_version=3 sees it on heart/pickup channel, NOT arrow channel.
            env.emulator._data.memory.assign(0x750, "|u1", pit_y - 4)
            env.emulator._data.memory.assign(0x751, "|u1", 129)
            env.emulator._data.memory.assign(0x752, "|u1", 1)
            env.emulator._data.memory.assign(0x753, "|u1", (pit_x + 16) % 256)
            env._item_before = (129, pit_y - 4)
            obs_with_item = env._observe()
            self.assertEqual(enemy_list.arrows(enemy_list.ram(env.emulator)), [])
            self.assertGreaterEqual(float(obs_with_item["map"][8].sum()), 1.0)
            self.assertEqual(float(obs_with_item["map"][9].sum()), 0.0)
            hearts = obs_with_item["entities"][obs_with_item["entities"][:, 5] > 0.5]
            self.assertGreaterEqual(len(hearts), 1)
            # Walk RIGHT (action 2) into the Chalice: should heal 3 -> 7 and pay per_pickup + 4 * per_hp_healed.
            total_r = 0.0
            for _ in range(10):
                _, r, done, trunc, _ = env.step(2)
                total_r += r
                if env.pickups_collected >= 1 or done or trunc:
                    break
            self.assertEqual(env.pickups_collected, 1)
            self.assertGreaterEqual(env.reading.health, 7)
            self.assertGreater(env.reading.health, 3)
            self.assertGreaterEqual(total_r, 2.0 + 4 * 0.8 - 1e-4)
        finally:
            env.close()


class TestObsV4TemporalMemory(unittest.TestCase):
    """Verify obs_version 4 temporal memory (recent dwell, stall/progress/action scalars, enemy accel) and lossless v3->v4 widening."""

    def test_entity_acceleration_and_v4_shapes_and_lossless_v3_widening(self):
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from experiments.play_real import stage_env
        from experiments.record_video import map_picture
        from experiments.train_gym.env import GymEnv
        from experiments.train_gym.map_network import MapExtractorV2
        from experiments.train_gym.train import widen, widening
        from experiments.train_screen import block_map, enemy_list

        # 1) Enemy acceleration (ax, ay) across 3 consecutive frames, including wrap seam.
        t0 = {0x760: (65, 124, 20)}
        t1 = {0x760: (65, -128, 18)}   # vx=+4, vy=-2
        t2 = {0x760: (65, -122, 12)}   # vx=+6 (ax=+2 -> +0.5), vy=-6 (ay=-4 -> -1.0)
        vel_t1 = enemy_list.enemy_velocities(t1, t0)
        stats = {0x760: (0.25, 0.2)}
        e4 = enemy_list.entities_v4(t2, t1, vel_before=vel_t1, combat_stats=stats)
        self.assertEqual(e4.shape, (12, 11))
        self.assertAlmostEqual(float(e4[0, 3]), 6.0 / 8.0, places=5)
        self.assertAlmostEqual(float(e4[0, 4]), -6.0 / 8.0, places=5)
        self.assertAlmostEqual(float(e4[0, 7]), 0.25, places=5)
        self.assertAlmostEqual(float(e4[0, 8]), 0.2, places=5)
        self.assertAlmostEqual(float(e4[0, 9]), 0.5, places=5)
        self.assertAlmostEqual(float(e4[0, 10]), -1.0, places=5)

        # 2) Gym & real-stage parity + lossless widening from v3 checkpoint.
        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["kinds"] = {"flat": 1}
        cfg["view"] = {"style": "map", "obs_version": 4, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["nose_room"] = dict(cfg["nose_room"], share=0.0)

        genv = GymEnv(cfg)
        try:
            obs0, _ = genv.reset(seed=0, options={"kind": "flat", "start": 0, "enemies": False})
            self.assertEqual(obs0["map"].shape, (13, 18, 16))
            self.assertEqual(obs0["numbers"].shape, (18,))
            self.assertEqual(obs0["entities"].shape, (12, 11))
            self.assertGreater(float(obs0["map"][12, block_map.PIT_ROW, block_map.PIT_COLUMN]), 0.1)
            self.assertAlmostEqual(float(obs0["numbers"][12]), -1.0, places=5)  # stall_pressure starts at -1

            # Step right+shoot for 10 steps without climbing: action EMAs, dwell, and stall_pressure all move.
            obs_n = obs0
            for _ in range(10):
                obs_n, _, done, trunc, _ = genv.step(9)  # ("RIGHT", "B")
                if done or trunc:
                    break
            self.assertGreater(float(obs_n["numbers"][12]), float(obs0["numbers"][12]))  # stall pressure rose
            self.assertGreater(float(obs_n["numbers"][14]), 0.5)   # ema_x > 0 (moving RIGHT)
            self.assertGreater(float(obs_n["numbers"][17]), 0.5)   # ema_shoot > 0 (pressing B)
            self.assertGreater(float(obs_n["map"][12].sum()), 0.2) # fading dwell trail active

            # Video renderer handles obs_version=4 cleanly.
            pic = map_picture(obs_n)
            self.assertEqual(pic.ndim, 3)

            model_v4 = PPO("MultiInputPolicy", genv, device="cpu", policy_kwargs={"features_extractor_class": MapExtractorV2})
            self.assertLess(sum(p.numel() for p in model_v4.policy.parameters()), 600_000)

            src_v3 = REPO / "experiments" / "train_gym" / "runs" / "072-v3_clean_decoy_s2push" / "model_at_45_minutes.zip"
            if src_v3.exists():
                self.assertTrue(widening(src_v3, genv))
                saved_v3 = PPO.load(src_v3, device="cpu")
                widen(model_v4, saved_v3)
                obs_v3 = {"map": obs_n["map"][:12], "numbers": obs_n["numbers"][:10], "entities": obs_n["entities"][:, :9]}
                with torch.no_grad():
                    t_v3, _ = saved_v3.policy.obs_to_tensor(obs_v3)
                    t_v4, _ = model_v4.policy.obs_to_tensor(obs_n)
                    d_v3 = saved_v3.policy.get_distribution(t_v3).distribution.logits
                    d_v4 = model_v4.policy.get_distribution(t_v4).distribution.logits
                    val_v3 = saved_v3.policy.predict_values(t_v3)
                    val_v4 = model_v4.policy.predict_values(t_v4)
                self.assertLess(float((d_v3 - d_v4).abs().max()), 1e-5)
                self.assertLess(float((val_v3 - val_v4).abs().max()), 1e-5)
        finally:
            genv.close()

        for stage in (1, 2):
            renv, _ = stage_env(dict(cfg, judge_stage=stage))
            try:
                robs, _ = renv.reset(seed=100)
                self.assertEqual(robs["map"].shape, (13, 18, 16))
                self.assertEqual(robs["numbers"].shape, (18,))
                self.assertEqual(robs["entities"].shape, (12, 11))
                act, _ = model_v4.predict(robs, deterministic=True)
                robs2, _, _, _, _ = renv.step(act)
                self.assertEqual(robs2["map"].shape, (13, 18, 16))
                self.assertEqual(robs2["numbers"].shape, (18,))
            finally:
                renv.close()


class TestObsV5FullGameAndGuardrails(unittest.TestCase):
    """Verify obs_version 5, clean_v2, non-wrapping conv safety, lossless 077->v5 widening,
    capped low-HP gym, multi-stage blind parity (1-1..3-1), and No-Collapse promotion guardrail."""

    def test_obs_v5_lossless_widening_from_077_and_clean_v2(self):
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from experiments.record_video import map_picture
        from experiments.train_gym.env import GymEnv
        from experiments.train_gym.map_network import MapExtractorV2
        from experiments.train_gym.train import widen, widening
        from experiments.train_screen.env import CLEAN_ACTIONS, CLEAN_ACTIONS_V2

        self.assertEqual(len(CLEAN_ACTIONS), 19)
        self.assertEqual(len(CLEAN_ACTIONS_V2), 20)
        self.assertEqual(CLEAN_ACTIONS_V2[:19], CLEAN_ACTIONS)
        self.assertEqual(CLEAN_ACTIONS_V2[19], ("UP",))

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean"
        cfg["arch"] = "map_v2"
        cfg["kinds"] = {"flat": 1}
        cfg["view"] = {"style": "map", "obs_version": 5, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["nose_room"] = dict(cfg["nose_room"], share=0.0)

        genv = GymEnv(cfg)
        try:
            obs0, _ = genv.reset(seed=0, options={"kind": "flat", "start": 0, "enemies": True})
            self.assertEqual(obs0["map"].shape, (16, 18, 16))
            self.assertEqual(obs0["numbers"].shape, (22,))
            self.assertEqual(obs0["entities"].shape, (12, 17))
            self.assertEqual(float(obs0["numbers"][18]), 0.0)   # goal_dx
            self.assertEqual(float(obs0["numbers"][19]), 1.0)   # goal_dy
            self.assertEqual(float(obs0["numbers"][20]), 1.0)   # wraps_horizontally
            self.assertEqual(float(obs0["numbers"][21]), -1.0)  # not eggplant-cursed

            obs_n = obs0
            for _ in range(8):
                obs_n, _, done, trunc, _ = genv.step(9)
                if done or trunc:
                    break
            pic = map_picture(obs_n)
            self.assertEqual(pic.ndim, 3)

            model_v5 = PPO("MultiInputPolicy", genv, device="cpu", policy_kwargs={"features_extractor_class": MapExtractorV2})
            self.assertLess(sum(p.numel() for p in model_v5.policy.parameters()), 600_000)

            src_v4 = REPO / "experiments" / "train_gym" / "runs" / "077-v4_ent_balanced" / "model.zip"
            if src_v4.exists():
                self.assertTrue(widening(src_v4, genv))
                saved_v4 = PPO.load(src_v4, device="cpu")
                widen(model_v5, saved_v4)
                obs_v4 = {"map": obs_n["map"][:13], "numbers": obs_n["numbers"][:18], "entities": obs_n["entities"][:, :11]}
                with torch.no_grad():
                    t_v4, _ = saved_v4.policy.obs_to_tensor(obs_v4)
                    t_v5, _ = model_v5.policy.obs_to_tensor(obs_n)
                    d_v4 = saved_v4.policy.get_distribution(t_v4).distribution.logits
                    d_v5 = model_v5.policy.get_distribution(t_v5).distribution.logits
                    val_v4 = saved_v4.policy.predict_values(t_v4)
                    val_v5 = model_v5.policy.predict_values(t_v5)
                self.assertLess(float((d_v4 - d_v5).abs().max()), 1e-5)
                self.assertLess(float((val_v4 - val_v5).abs().max()), 1e-5)
        finally:
            genv.close()

        # Also verify clean -> clean_v2 action + obs widening equivalence on actions 0..18.
        cfg_v2 = dict(cfg, buttons="clean_v2")
        genv2 = GymEnv(cfg_v2)
        try:
            self.assertEqual(genv2.action_space.n, 20)
            self.assertEqual(genv2.held(19), ("UP",))
            obs_a, _ = genv2.reset(seed=0, options={"kind": "flat", "start": 0, "enemies": False})
            model_v5_act20 = PPO("MultiInputPolicy", genv2, device="cpu", policy_kwargs={"features_extractor_class": MapExtractorV2})
            src_v4 = REPO / "experiments" / "train_gym" / "runs" / "077-v4_ent_balanced" / "model.zip"
            if src_v4.exists():
                self.assertTrue(widening(src_v4, genv2))
                saved_v4 = PPO.load(src_v4, device="cpu")
                widen(model_v5_act20, saved_v4)
                obs_v4 = {"map": obs_a["map"][:13], "numbers": obs_a["numbers"][:18], "entities": obs_a["entities"][:, :11]}
                with torch.no_grad():
                    t_v4, _ = saved_v4.policy.obs_to_tensor(obs_v4)
                    t_v5, _ = model_v5_act20.policy.obs_to_tensor(obs_a)
                    d_v4 = saved_v4.policy.get_distribution(t_v4).distribution.logits
                    d_v5 = model_v5_act20.policy.get_distribution(t_v5).distribution.logits
                    val_v4 = saved_v4.policy.predict_values(t_v4)
                    val_v5 = model_v5_act20.policy.predict_values(t_v5)
                self.assertLess(float((d_v4 - d_v5[:, :19]).abs().max()), 1e-5)
                self.assertLess(float((val_v4 - val_v5).abs().max()), 1e-5)
                self.assertLess(float(d_v5[0, 19]), -10.0)
        finally:
            genv2.close()

    def test_non_wrapping_conv_padding_safety(self):
        import torch
        from experiments.train_gym.map_network import WrapConvStride

        conv = WrapConvStride(1, 1, stride=1)
        with torch.no_grad():
            conv.conv.weight.fill_(1.0)
            conv.conv.bias.zero_()
            x = torch.zeros(2, 1, 5, 16)
            x[:, :, 2, 15] = 1.0  # impulse on right edge column 15
            wraps = torch.tensor([True, False])
            out = conv(x, wraps=wraps)
        # Sample 0 wraps: impulse on col 15 leaks to col 0.
        self.assertGreater(float(out[0, 0, 2, 0]), 0.5)
        # Sample 1 does NOT wrap: col 0 stays strictly 0.0.
        self.assertAlmostEqual(float(out[1, 0, 2, 0]), 0.0, places=6)

    def test_capped_low_hp_gym_and_all_underworld_sources(self):
        from experiments.train_gym.env import GymEnv

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1+composite-3"
        cfg["buttons"] = "clean_v2"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 5, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"flat": 1, "endurance": 1}
        cfg["starts"] = {"true_start_share": 1.0, "settle_frames": 20}
        cfg["enemies"] = {
            "share": 1.0,
            "lowest_health": 2,
            "short_climb_max_screens": 3,
            "short_climb_health_range": [2, 3],
            "long_climb_health_range": [2, 4],
            "all_underworld_sources": True,
        }
        env = GymEnv(cfg)
        try:
            short_hps, long_hps = set(), set()
            for s in range(12):
                env.reset(seed=s, options={"kind": "flat", "start": 0, "enemies": True})
                short_hps.add(env.reading.health)
            for s in range(12):
                env.reset(seed=100 + s, options={"kind": "endurance", "start": 0, "enemies": True})
                long_hps.add(env.reading.health)
            self.assertTrue(all(2 <= h <= 3 for h in short_hps), f"short HPs out of [2, 3]: {sorted(short_hps)}")
            self.assertTrue(all(2 <= h <= 4 for h in long_hps), f"long HPs out of [2, 4]: {sorted(long_hps)}")
        finally:
            env.close()

    def test_multistage_blind_parity_and_promotion_guardrail(self):
        from experiments.bench import check_promotion, compute_scores
        from experiments.play_real import stage_env

        cfg = {
            "view": {"style": "map", "obs_version": 5, "enemies": False, "enemy_kinds": 2, "start_door": "solid"},
            "frames_seen": 3,
            "buttons": "clean_v2",
            "frames_per_step": 4,
        }
        for stage, expected_wraps, expected_gdx, expected_gdy in [
            ("1-1", 1.0, 0.0, 1.0),
            ("1-3", 1.0, 0.0, 1.0),
            ("1-4", -1.0, None, None),
            ("2-1", -1.0, 1.0, 0.0),
            ("3-1", 1.0, 0.0, 1.0),
        ]:
            env, _ = stage_env(dict(cfg, judge_stage=stage))
            try:
                obs, _ = env.reset(seed=100)
                self.assertEqual(obs["map"].shape, (16, 18, 16))
                self.assertEqual(obs["numbers"].shape, (22,))
                self.assertEqual(obs["entities"].shape, (12, 17))
                self.assertGreater(float(obs["map"][:3].sum()), 5.0, f"{stage} map terrain should not be blank")
                self.assertEqual(float(obs["numbers"][20]), expected_wraps, f"{stage} wraps_horizontally mismatch")
                if expected_gdx is not None:
                    self.assertEqual(float(obs["numbers"][18]), expected_gdx)
                    self.assertEqual(float(obs["numbers"][19]), expected_gdy)
                obs2, _, _, _, _ = env.step(2)  # RIGHT
                self.assertEqual(obs2["map"].shape, (16, 18, 16))
            finally:
                env.close()

        # Verify No-Collapse promotion guardrail: improves composite & no >15% drop -> PROMOTE; single-stage cliff -> HOLD.
        base = {
            "gym_no_enemies": {"rate": 0.90}, "gym_enemies": {"rate": 0.90}, "gym_low_hp": {"rate": 0.80},
            "nose_room_random_hp": {"rate": 0.90},
            "stage1": {"median_px": 1900, "p90_px": 2600, "clear_rate": 0.10},
            "stage1_noisy": {"median_px": 1800, "p90_px": 2400, "clear_rate": 0.04},
            "stage2": {"median_px": 1100, "p90_px": 1600, "clear_rate": 0.0},
            "stage2_noisy": {"median_px": 900, "p90_px": 1500, "clear_rate": 0.0},
            "stage1_3": {"median_px": 900, "p90_px": 1500, "clear_rate": 0.0},
            "stage1_4": {"median_px": 240, "p90_px": 480, "clear_rate": 0.0, "mean_unique_rooms": 2.0},
            "stage2_1": {"median_px": 400, "p90_px": 800, "clear_rate": 0.0},
            "stage3_1": {"median_px": 700, "p90_px": 1200, "clear_rate": 0.0},
        }
        better = {**base, "stage1": {"median_px": 2100, "p90_px": 2680, "clear_rate": 0.16}}
        ok, reasons = check_promotion(better, base)
        self.assertTrue(ok, f"expected PROMOTE, got reasons={reasons}")

        collapsed = {**better, "stage2": {"median_px": 500, "p90_px": 800, "clear_rate": 0.0}}
        ok_c, reasons_c = check_promotion(collapsed, base)
        self.assertFalse(ok_c)
        self.assertTrue(any("stage2 collapsed" in r for r in reasons_c))
        _, comp = compute_scores(better)
        self.assertGreater(comp, 0.0)
        self.assertLessEqual(comp, 100.0)

    def test_world3_skyworld_slice_a_gym_and_bimodal_hp(self):
        from experiments.train_gym.env import GymEnv

        cfg = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
        cfg["pool"] = "test-1"
        cfg["buttons"] = "clean_v2"
        cfg["arch"] = "map_v2"
        cfg["view"] = {"style": "map", "obs_version": 5, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
        cfg["kinds"] = {"thin-floors": 1}
        cfg["starts"] = {"true_start_share": 1.0, "settle_frames": 20}
        cfg["world3"] = {"share": 1.0}
        cfg["enemies"] = {
            "share": 1.0,
            "lowest_health": 2,
            "short_climb_max_screens": 3,
            "short_climb_health_range": [2, 3],
            "long_climb_health_range": [2, 4],
            "full_hp_share": 0.5,
        }
        env = GymEnv(cfg)
        try:
            hps = set()
            for s in range(12):
                obs, _ = env.reset(seed=s)
                self.assertEqual(obs["map"].shape, (16, 18, 16))
                self.assertEqual(obs["numbers"].shape, (22,))
                self.assertEqual(obs["entities"].shape, (12, 17))
                # Confirm emulator is genuinely in World 3 (0x012F == 2) and terrain is non-blank.
                self.assertEqual(int(env.emulator.memory()[0][0x12F]), 2)
                self.assertGreater(float(obs["map"][:2].sum()), 5.0)
                hps.add(env.reading.health)
                obs2, _, _, _, _ = env.step(6)  # ("RIGHT", "A")
                self.assertEqual(obs2["map"].shape, (16, 18, 16))
            self.assertTrue(any(h <= 3 for h in hps), f"expected low HP in bimodal sample, got {sorted(hps)}")
            self.assertTrue(any(h >= 5 for h in hps), f"expected high/full HP in bimodal sample, got {sorted(hps)}")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
