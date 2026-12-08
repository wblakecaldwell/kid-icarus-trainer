"""Checks for src/emulator.py: the adopted emulator and ROM (R-009), and snapshots.

These tests need the ROM beside the repository. If it is missing they fail and
say so; they are never skipped.
"""

import tempfile
import unittest
from pathlib import Path

from src import emulator as emu


class TestEmulatorIdentity(unittest.TestCase):
    def test_installed_emulator_is_the_adopted_one_r009(self):
        self.assertEqual(emu.identity_problems(*emu.installed_identity()), [])

    def test_wrong_core_fails_r009(self):
        package, _ = emu.installed_identity()
        problems = emu.identity_problems(package, "0" * 64)
        self.assertTrue(problems)
        self.assertIn("core fingerprint", problems[0])

    def test_wrong_package_version_fails_r009(self):
        _, core = emu.installed_identity()
        self.assertTrue(emu.identity_problems("0.0.0", core))

    def test_our_rom_is_accepted(self):
        self.assertEqual(emu.rom_problems(emu.rom_path()), [])

    def test_different_rom_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "other.nes"
            other.write_bytes(b"not the game")
            self.assertIn("not the expected", emu.rom_problems(other)[0])
            with self.assertRaises(emu.EmulatorMismatch):
                emu.Emulator(other)

    def test_missing_rom_is_reported(self):
        self.assertIn("ROM not found", emu.rom_problems(Path("/nowhere/game.nes"))[0])


class TestSnapshots(unittest.TestCase):
    def setUp(self):
        self.game = emu.Emulator()
        self.addCleanup(self.game.close)
        self.game.step(frames=400)
        self.game.step(["START"], 4)
        self.game.step(frames=60)
        self.game.step(["START"], 4)
        self.game.step(frames=320)

    def test_snapshot_restores_exactly(self):
        snapshot = self.game.save()
        self.game.step(["RIGHT"], 60)
        self.game.step(["A"], 30)
        expected = self.game.fingerprint()
        self.game.load(snapshot)
        self.game.step(["RIGHT"], 60)
        self.game.step(["A"], 30)
        self.assertEqual(self.game.fingerprint(), expected)

    def test_different_inputs_after_restore_differ(self):
        """The broken example: the fingerprint must tell two different runs apart."""
        snapshot = self.game.save()
        self.game.step(["RIGHT"], 60)
        expected = self.game.fingerprint()
        self.game.load(snapshot)
        self.game.step(["LEFT"], 60)
        self.assertNotEqual(self.game.fingerprint(), expected)

    def test_unknown_button_is_refused(self):
        with self.assertRaises(ValueError):
            self.game.step(["TURBO"])

    def test_second_emulator_after_close(self):
        """Closing releases the emulator; the library allows only one at a time."""
        self.game.close()
        again = emu.Emulator()
        again.step(frames=2)
        again.close()


if __name__ == "__main__":
    unittest.main()
