"""SHA-256 fingerprints of pinned replay files used by foundation tests."""

import hashlib
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FIRST_STEPS_REPLAY_SHA256 = "6702376bed82e5aece3b205232656222764c9bcf074fdb711e5872e923c5933e"


def fingerprint_problems(path, expected):
    """Return a problem if the file's SHA-256 is not the approved one."""
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return [] if actual == expected else [f"{Path(path).name} changed since it was approved: {actual}"]


class TestFirstStepsReplayPin(unittest.TestCase):
    """The replay file itself must not be swapped for another that also verifies."""

    PATH = REPO / "tests" / "data" / "first_steps.replay.json"

    def test_first_steps_replay_matches_recorded_fingerprint(self):
        self.assertEqual(fingerprint_problems(self.PATH, FIRST_STEPS_REPLAY_SHA256), [])

    def test_changed_first_steps_replay_fails_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / "first_steps.replay.json"
            altered.write_text(self.PATH.read_text().replace('"RIGHT"', '"LEFT"', 1))
            self.assertTrue(fingerprint_problems(altered, FIRST_STEPS_REPLAY_SHA256))


class TestDeathReplayPins(unittest.TestCase):
    """The search-made replays of specs 003 and 004, as generated on 2026-10-11 and 12."""

    PINS = {
        "climb_and_fall.replay.json": "159622ed2cac47636b45e18a989bbbe1114706f1d592fa8c09dc6c804b2c56f5",
        "stage1_clear.replay.json": "9f2e5b097ab62e6ca19f8f4e9ab99ef2aed18434b5225680a40da6706ca29995",
        "climb_and_hit.replay.json": "83d3020dea07b9f6a18e69e1850c89a882a9b85157c880cd283b9eaa0b35a64b",
    }

    def test_death_replays_match_recorded_fingerprints(self):
        for name, expected in self.PINS.items():
            self.assertEqual(fingerprint_problems(REPO / "tests" / "data" / name, expected), [])

    def test_swapped_death_replays_fail_fingerprints(self):
        names = list(self.PINS)
        for name, other in zip(names, names[1:] + names[:1]):
            self.assertTrue(fingerprint_problems(REPO / "tests" / "data" / other, self.PINS[name]))


if __name__ == "__main__":
    unittest.main()
