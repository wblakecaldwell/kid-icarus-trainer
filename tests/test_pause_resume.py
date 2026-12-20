import tempfile
import threading
import time
import unittest
from pathlib import Path

from experiments import pause_training
from experiments.train_gym.train import Progress


class TestPauseResume(unittest.TestCase):
    def test_cli_pause_resume_toggle_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            pf = Path(tmp) / ".pause"
            self.assertFalse(pause_training.is_paused(pf))

            rc = pause_training.main(["pause", "--file", str(pf)])
            self.assertEqual(rc, 0)
            self.assertTrue(pf.exists())

            rc = pause_training.main(["status", "--file", str(pf)])
            self.assertEqual(rc, 0)

            rc = pause_training.main(["resume", "--file", str(pf)])
            self.assertEqual(rc, 0)
            self.assertFalse(pf.exists())

            rc = pause_training.main(["toggle", "--file", str(pf)])
            self.assertEqual(rc, 0)
            self.assertTrue(pf.exists())

            rc = pause_training.main(["toggle", "--file", str(pf)])
            self.assertEqual(rc, 0)
            self.assertFalse(pf.exists())

    def test_wait_while_paused_blocks_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pf = Path(tmp) / ".pause"
            self.assertEqual(pause_training.wait_while_paused(pf, poll_seconds=0.02), 0.0)

            pf.write_text("paused\n", encoding="utf-8")
            flushed = []

            def unpause_later():
                time.sleep(0.12)
                pf.unlink()

            t = threading.Thread(target=unpause_later)
            t.start()
            paused = pause_training.wait_while_paused(
                pf,
                poll_seconds=0.02,
                label="test",
                on_pause=lambda: flushed.append(True),
            )
            t.join()
            self.assertEqual(len(flushed), 1)
            self.assertGreaterEqual(paused, 0.08)

    def test_wait_while_paused_breaks_on_stop_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            pf = Path(tmp) / ".pause"
            pf.write_text("paused\n", encoding="utf-8")
            stop_flag = {"requested": False}

            def request_stop():
                time.sleep(0.08)
                stop_flag["requested"] = True

            t = threading.Thread(target=request_stop)
            t.start()
            paused = pause_training.wait_while_paused(pf, stop_flag=stop_flag, poll_seconds=0.02, label="test")
            t.join()
            self.assertTrue(pf.exists())
            self.assertGreaterEqual(paused, 0.05)

    def test_progress_shifts_clocks_during_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            pf = Path(tmp) / ".pause"
            pf.write_text("paused\n", encoding="utf-8")

            cb = Progress(
                seconds=60.0,
                out=out,
                frames_per_step=4,
                kinds=["flat"],
                save_every_seconds=30.0,
                pause_file=pf,
                pause_poll_seconds=0.02,
            )
            t0 = time.time()
            cb.began = t0
            cb.saved = t0

            def unpause_later():
                time.sleep(0.12)
                pf.unlink()

            t = threading.Thread(target=unpause_later)
            t.start()
            paused = cb._maybe_pause()
            t.join()

            self.assertGreaterEqual(paused, 0.08)
            self.assertAlmostEqual(cb.began, t0 + paused, places=4)
            self.assertAlmostEqual(cb.saved, t0 + paused, places=4)
            self.assertAlmostEqual(cb.total_paused_seconds, paused, places=4)
            # Active elapsed time after unpausing should remain near zero
            self.assertLess(time.time() - cb.began, 0.05)


if __name__ == "__main__":
    unittest.main()
