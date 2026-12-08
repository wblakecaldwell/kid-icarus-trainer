"""Checks for the sound in src/watch.py (R-011) and the emulator's sound.

Nothing here opens a window or plays anything aloud. These tests need the ROM
beside the repository; if it is missing they fail and say so.
"""

import copy
import hashlib
import unittest
from pathlib import Path

import numpy as np

from src import replay as replays
from src.emulator import Emulator, audio_problems
from src.watch import SoundFeed, sound_problems

PINNED = Path(__file__).parent / "data" / "first_steps.replay.json"

# SHA-256 of the audio produced by the pinned demo replay (re-recorded with a jump on 2026-10-11).
# Do not update this hash to make a failing test pass.
APPROVED_SOUND_SHA256 = "66d96063caafa8aa204174d56056ca78424cf2eed1c527c83f226ab5769cb2bb"


def sound_of(replay):
    """A hash of all the sound a replay makes, and whether it played without problems."""
    digest = hashlib.sha256()
    with Emulator() as emulator:
        playback = replays.Playback(replay, emulator)
        while emulator.frame < replay["frames"]:
            emulator.step(next(playback._frames))
            digest.update(emulator.audio().tobytes())
    return digest.hexdigest()


class TestEmulatorSound(unittest.TestCase):
    def test_title_screen_makes_sound(self):
        with Emulator() as emulator:
            emulator.step(frames=300)
            samples = emulator.audio()
            per_frame = emulator.audio_rate() / emulator.frame_rate()
        self.assertEqual(audio_problems(samples), [])
        self.assertEqual(samples.dtype, np.int16)
        self.assertEqual(samples.shape[1], 2)
        self.assertLess(abs(len(samples) - per_frame), 1)

    def test_silent_block_is_reported(self):
        self.assertEqual(audio_problems(np.zeros((533, 2), dtype=np.int16)), ["the sound is silent"])

    def test_wrong_shape_is_rejected(self):
        self.assertIn("wrong form", audio_problems(np.ones(533, dtype=np.int16))[0])
        self.assertIn("wrong form", audio_problems(np.ones((0, 2), dtype=np.int16))[0])
        self.assertIn("wrong form", audio_problems(np.ones((533, 2), dtype=np.float32))[0])

    def test_pinned_replay_makes_the_sound_the_user_approved(self):
        """D-017: the sound of the re-recorded replay. RV-008 approved the first recording's sound."""
        self.assertEqual(sound_of(replays.load(PINNED)), APPROVED_SOUND_SHA256)

    def test_same_replay_makes_the_same_sound(self):
        replay = replays.load(PINNED)
        self.assertEqual(sound_of(replay), sound_of(replay))

    def test_changed_button_makes_different_sound(self):
        replay = replays.load(PINNED)
        broken = copy.deepcopy(replay)
        # Remove the shots.
        for press in broken["inputs"]:
            if press[0] == ["B"]:
                press[0] = []
        self.assertNotEqual(sound_of(replay), sound_of(broken))
        self.assertNotEqual(sound_of(broken), APPROVED_SOUND_SHA256)


class TestSoundFeed(unittest.TestCase):
    def test_sound_comes_out_unchanged_and_in_order_r011(self):
        feed = SoundFeed()
        feed.put(b"abcd")
        feed.put(b"efgh")
        self.assertEqual(feed.take(6, 4), b"abcdef")
        self.assertEqual(feed.take(100, 4), b"gh")
        self.assertEqual((feed.received, feed.taken, feed.silence), (8, 8, 0))

    def test_dry_feed_gives_silence_and_does_not_stall_r011(self):
        feed = SoundFeed()
        self.assertEqual(feed.take(100, 4), bytes(4))
        feed.put(b"ab")
        self.assertEqual(feed.take(100, 4), b"ab")
        self.assertEqual(feed.take(100, 4), bytes(4))
        self.assertEqual((feed.taken, feed.silence), (2, 8))

    def test_played_sound_passes_r011(self):
        feed = SoundFeed()
        feed.put(b"abcd")
        feed.take(4, 4)
        self.assertEqual(sound_problems(feed, sound_on=True), [])

    def test_feed_that_received_nothing_fails_r011(self):
        feed = SoundFeed()
        feed.take(100, 4)
        self.assertIn("never reached the window", sound_problems(feed, sound_on=True)[0])

    def test_sound_never_played_fails_r011(self):
        feed = SoundFeed()
        feed.put(b"abcd")
        self.assertIn("none of the game's sound was played", sound_problems(feed, sound_on=True)[0])

    def test_no_sound_option_is_not_a_failure_r011(self):
        self.assertEqual(sound_problems(SoundFeed(), sound_on=False), [])


if __name__ == "__main__":
    unittest.main()
