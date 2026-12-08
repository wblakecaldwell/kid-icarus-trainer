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


if __name__ == "__main__":
    unittest.main()
