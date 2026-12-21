import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments import continuous_train as ct


class TestContinuousTrain(unittest.TestCase):
    def test_format_wave_digest(self):
        entries = [
            {
                "run_id": "093-v5_soup_wave_maint",
                "copy": "model",
                "composite_score": 40.36,
                "hypothesis": "Test low wave share.",
                "finding": "Hit 10/100 S1 clears.",
                "metrics": {
                    "stage1": {"clears": 5, "median_px": 2052},
                    "stage1_noisy": {"clears": 5, "median_px": 2053},
                    "stage2": {"median_px": 859, "endings": {"died_fall": 23}},
                    "stage2_noisy": {"median_px": 859, "endings": {"died_fall": 23}},
                    "stage1_3": {"median_px": 808},
                    "stage3_1": {"median_px": 814},
                    "gym_low_hp": {"rate": 0.8312},
                    "gym_enemies": {"mean_kills": 1.96},
                    "nose_room_random_hp": {"rate": 0.82},
                },
            }
        ]
        md = ct.format_wave_digest(entries)
        self.assertIn("093-v5_soup_wave_maint/model", md)
        self.assertIn("40.36", md)
        self.assertIn("5/5 (2052/2053)", md)
        self.assertIn("859/859 (23/23)", md)
        self.assertIn("83.1%", md)
        self.assertIn("1.96", md)
        self.assertIn("Hit 10/100 S1 clears.", md)

    def test_parse_wave_plan_valid_and_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wave_02_plan.json"
            p.write_text(
                json.dumps({
                    "wave_summary": "Wave 1 fixed low-HP survival.",
                    "strategy": "Fix narrow-ledge falls in Wave 2.",
                    "stop_campaign": False,
                    "runs": [
                        {"minutes": 999, "focus": "Run A"},
                        {"minutes": 1, "focus": "Run B"},
                    ],
                }),
                encoding="utf-8",
            )
            plan = ct.parse_wave_plan(p, expected_runs=3, default_minutes=45, fallback_focus="Default")
            self.assertTrue(plan["parsed_ok"])
            self.assertFalse(plan["stop_campaign"])
            self.assertEqual(len(plan["runs"]), 3)
            self.assertEqual(plan["runs"][0], {"minutes": 180, "focus": "Run A"})
            self.assertEqual(plan["runs"][1], {"minutes": 5, "focus": "Run B"})
            self.assertEqual(plan["runs"][2], {"minutes": 45, "focus": "Default"})

    def test_parse_wave_plan_fallbacks_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            plan = ct.parse_wave_plan(missing, expected_runs=2, default_minutes=30, fallback_focus="Keep pushing")
            self.assertFalse(plan["parsed_ok"])
            self.assertEqual(len(plan["runs"]), 2)
            self.assertEqual(plan["runs"][0]["focus"], "Keep pushing")

            stop_p = Path(tmp) / "stop.json"
            stop_p.write_text(json.dumps({"stop_campaign": True, "stop_reason": "Goal met", "runs": []}), encoding="utf-8")
            stop_plan = ct.parse_wave_plan(stop_p, expected_runs=3, default_minutes=30, fallback_focus="x")
            self.assertTrue(stop_plan["parsed_ok"])
            self.assertTrue(stop_plan["stop_campaign"])
            self.assertEqual(stop_plan["runs"], [])

    def test_auto_commit_wave_safety_and_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
            (repo / "STATUS.md").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "STATUS.md"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

            # Clean tree -> nothing to commit
            ok, msg = ct.auto_commit_wave(1, 2, "clean", repo_dir=repo, run_tests=False)
            self.assertFalse(ok)
            self.assertIn("nothing to commit", msg)

            # Untracked blocked file -> refuse
            (repo / "stray.zip").write_bytes(b"PK\x03\x04")
            ok, msg = ct.auto_commit_wave(1, 2, "bad file", repo_dir=repo, run_tests=False)
            self.assertFalse(ok)
            self.assertIn("blocked file type", msg)
            (repo / "stray.zip").unlink()

            # Valid change -> commit succeeds
            (repo / "STATUS.md").write_text("v2\n", encoding="utf-8")
            ok, msg = ct.auto_commit_wave(1, 3, "Wave 1 improved S1 clears", repo_dir=repo, run_tests=False)
            self.assertTrue(ok, msg)
            self.assertIn("committed", msg)
            log = subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=str(repo), text=True).strip()
            self.assertIn("Overnight wave 1/3: Wave 1 improved S1 clears", log)

            # Continuous mode commit message
            (repo / "STATUS.md").write_text("v3\n", encoding="utf-8")
            ok, msg = ct.auto_commit_wave(2, 0, "Round 2 improved W3", repo_dir=repo, run_tests=False)
            self.assertTrue(ok, msg)
            log = subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=str(repo), text=True).strip()
            self.assertIn("Continuous round 2: Round 2 improved W3", log)

    def test_dry_run_multi_wave(self):
        res = subprocess.run(
            [sys.executable, str(ct.REPO_DIR / "experiments" / "continuous_train.py"), "--waves", "3", "--runs", "4", "--minutes", "45", "--dry-run"],
            cwd=str(ct.PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("DRY RUN WORKER COMMAND", res.stdout)
        self.assertIn("DRY RUN DIRECTOR COMMAND", res.stdout)
        self.assertIn("wave_02_plan.json", res.stdout)

    def test_dry_run_continuous_default(self):
        res = subprocess.run(
            [sys.executable, str(ct.REPO_DIR / "experiments" / "continuous_train.py"), "--dry-run"],
            cwd=str(ct.PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("waves=continuous, runs/wave=1", res.stdout)
        self.assertIn("max_hours=unlimited", res.stdout)
        self.assertIn("DRY RUN WORKER COMMAND", res.stdout)
        self.assertIn("DRY RUN DIRECTOR COMMAND", res.stdout)
        self.assertIn("Round 1 (continuous)", res.stdout)


if __name__ == "__main__":
    unittest.main()
