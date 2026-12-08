"""Pure Gym invariant: training uses 0% real stages; Stage 1 and Stage 2+ are strictly held-out blind tests.

train.py refuses any config that violates this.
"""

import unittest
from pathlib import Path

import yaml

from experiments.train_gym.pay import real_stage_problems

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "experiments" / "train_gym" / "config.yaml"


def settings():
    return yaml.safe_load(CONFIG.read_text())


class PureGymInvariant(unittest.TestCase):
    def test_default_config_uses_zero_real_stage(self):
        self.assertEqual(real_stage_problems(settings()), [])

    def test_any_real_stage_share_is_refused(self):
        for share in (0.01, 0.1, 0.5):
            config = settings()
            config["real_stage"] = dict(config["real_stage"], share=share)
            self.assertTrue(real_stage_problems(config), f"expected share={share} to be refused")

    def test_stage_two_training_is_refused(self):
        config = settings()
        config["real_stage"] = dict(config["real_stage"], share=0.05, stage=2)
        self.assertTrue(real_stage_problems(config))


if __name__ == "__main__":
    unittest.main()
