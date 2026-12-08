"""Checks for src/replay.py (R-010): a replay plays back to what it recorded.

Each check has a passing example and a deliberately broken one. These tests
need the ROM beside the repository; if it is missing they fail and say so.
"""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src import replay as replays
from src.constants import REPO, constant
from src.emulator import Emulator

PINNED = Path(__file__).parent / "data" / "first_steps.replay.json"


def record_short_run():
    with Emulator() as emulator:
        recorder = replays.Recorder(emulator)
        recorder.step((), 400)
        recorder.step(["START"], 4)
        recorder.step((), 60)
        recorder.step(["START"], 4)
        recorder.step((), 320)
        recorder.step(["RIGHT"], 50)
        recorder.step(["A"], 12)
        recorder.step((), 400)
        return recorder.finish()


class TestPinnedReplay(unittest.TestCase):
    def setUp(self):
        self.replay = replays.load(PINNED)

    def test_pinned_replay_verifies_r010(self):
        self.assertEqual(replays.verify(self.replay), [])

    def test_changed_button_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        index = next(i for i, (buttons, _) in enumerate(broken["inputs"]) if buttons == ["RIGHT"])
        broken["inputs"][index][0] = ["LEFT"]
        problems = replays.verify(broken)
        self.assertEqual(problems, ["fingerprint at frame 1200 did not match"])

    def test_wrong_end_fingerprint_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["end"] = "0" * 64
        problems = replays.verify(broken)
        self.assertEqual(len(problems), 1)
        self.assertIn("at the end", problems[0])

    def test_wrong_checkpoint_fingerprint_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["checkpoints"][0][1] = "0" * 64
        spacing = constant("replay_checkpoint_frames")
        self.assertEqual(replays.verify(broken), [f"fingerprint at frame {spacing} did not match"])

    def test_replay_naming_another_rom_is_refused_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["rom_sha256"] = "0" * 64
        self.assertEqual(replays.verify(broken), ["the replay names a different ROM from the one in use"])

    def test_replay_naming_another_core_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["core_sha256"] = "0" * 64
        self.assertIn("different emulator core", replays.verify(broken)[0])

    def test_missing_checkpoint_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        del broken["checkpoints"][0]
        self.assertIn("fingerprint is required every", replays.verify(broken)[0])

    def test_frames_not_adding_up_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["inputs"][-1][1] += 5
        self.assertIn("do not add up", replays.verify(broken)[0])

    def test_unknown_button_fails_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["inputs"][1][0] = ["TURBO"]
        self.assertIn("unknown buttons", replays.verify(broken)[0])

    def test_pinned_replay_verifies_in_another_process_r010(self):
        """The same inputs give the same game in a separate process."""
        done = subprocess.run([sys.executable, "-m", "src.replay", "verify", str(PINNED)],
                              cwd=REPO, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("verified", done.stdout)

    def test_broken_replay_fails_in_another_process_r010(self):
        broken = copy.deepcopy(self.replay)
        broken["end"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.replay.json"
            path.write_text(json.dumps(broken))
            done = subprocess.run([sys.executable, "-m", "src.replay", "verify", str(path)],
                                  cwd=REPO, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("FAILED", done.stdout)


class TestRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recorded = record_short_run()

    def test_recorded_run_verifies_r010(self):
        self.assertEqual(replays.verify(self.recorded), [])

    def test_recorded_run_survives_saving_r010(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.replay.json"
            replays.save(self.recorded, path)
            self.assertEqual(replays.load(path), self.recorded)

    def test_run_cut_short_fails_r010(self):
        broken = copy.deepcopy(self.recorded)
        broken["inputs"][-1][1] -= 100
        broken["frames"] -= 100
        spacing = constant("replay_checkpoint_frames")
        broken["checkpoints"] = [c for c in broken["checkpoints"] if c[0] <= broken["frames"]]
        self.assertEqual(len(self.recorded["checkpoints"]), self.recorded["frames"] // spacing)
        problems = replays.verify(broken)
        self.assertEqual(len(problems), 1)
        self.assertIn("at the end", problems[0])

    def test_recording_must_begin_at_power_on(self):
        with Emulator() as emulator:
            emulator.step(frames=3)
            with self.assertRaises(ValueError):
                replays.Recorder(emulator)


if __name__ == "__main__":
    unittest.main()
