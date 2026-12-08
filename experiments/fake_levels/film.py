"""Makes a video, with the game's sound, of a made-up level being climbed.

Run from the repository root, after `prove level SEED SCREENS FOLDER` has
saved the buttons it pressed:
    venv/bin/python -m experiments.fake_levels.film FOLDER

The video goes in `videos/`, beside `repo/`, as `fake-level-seed-SEED-climb.mp4`.
It shows the checker's trial-and-error route, not a player: a way of seeing the
level, never a result. It needs the ffmpeg program.
"""

import json
import subprocess
import sys
from pathlib import Path

from experiments.fake_levels import generate, level
from src.emulator import Emulator

VIDEOS = Path(__file__).resolve().parents[3] / "videos"
ENLARGE = 3


def record(emulator, pressed, out, skip=0):
    """Press the buttons, one entry a frame, and save what the game shows and plays; the first `skip` frames are left out."""
    rate = emulator.frame_rate()
    VIDEOS.mkdir(exist_ok=True)
    pictures_only, sound_only = out.with_suffix(".pictures.mp4"), out.with_suffix(".sound.raw")
    height, width, _ = emulator.screen().shape
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width * ENLARGE}x{height * ENLARGE}", "-r", f"{rate:.4f}", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an", str(pictures_only)],
        stdin=subprocess.PIPE)
    shown = samples = 0
    speakers = 2
    with open(sound_only, "wb") as sound:
        for frame, buttons in enumerate(pressed):
            emulator.step(tuple(buttons), 1)
            if frame < skip:
                continue
            encoder.stdin.write(emulator.screen().repeat(ENLARGE, axis=0).repeat(ENLARGE, axis=1).tobytes())
            heard = emulator.audio()
            speakers = heard.shape[1]
            sound.write(heard.astype("<i2").tobytes())
            samples += len(heard)
            shown += 1
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg did not finish the video")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(pictures_only), "-f", "s16le",
         "-ar", str(round(samples / (shown / rate))), "-ac", str(speakers), "-i", str(sound_only),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(out)], check=True)
    pictures_only.unlink()
    sound_only.unlink()
    print(f"saved {out}: {shown / rate:.0f} seconds")


def main():
    saved = json.loads((Path(sys.argv[1]) / "pressed.json").read_text())
    seed, screens = saved["seed"], saved["screens"]
    emulator = Emulator()
    level.to_layout(emulator)
    ours, below_exit = generate.to_screens(generate.make_path(seed, screens), screens)
    level.install(emulator, ours, below_exit=below_exit)
    # most of the black wait before the stage appears is left out
    record(emulator, saved["pressed"], VIDEOS / f"fake-level-seed-{seed}-climb.mp4",
           skip=level.PLAY_BEGINS - level.LAYOUT_ARRIVES - 60)


if __name__ == "__main__":
    main()
