"""Records a short video of a screen-trained player's falls: the seconds before each one.

Run from the repository root:
    venv/bin/python -m experiments.record_falls RUN [FALLS] [SECONDS_BEFORE]

RUN is a run's number ("8") or its name, from experiments/train_screen/. The
player plays attempts from the start of stage 1 (seeds 100, 101, ...; buttons
sampled from its preferences, seed 100) until FALLS of them (default 5) have
ended in a fall. For each, the video shows the last SECONDS_BEFORE seconds
(default 12) up to the fall and a second after it, with the game's sound: the
game on the left and what the player was sent on the right, as in the
side-by-side videos. Between falls the picture goes black for half a second.
Attempts that end another way are played and left out.

It writes ../videos/NNN-name-falls.mp4, beside the repository and outside git,
because it is footage of the game. Needs ffmpeg. Prints where each attempt
ended. Nothing is judged.
"""

import subprocess
import sys
from collections import deque

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.record_video import ENLARGE, GAP_SECONDS, HERE, VIDEOS, beside, model_view
from experiments.runs import find_run
from experiments.train_screen.env import ScreenEnv
from experiments.train_screen.preview_views import enlarged

AFTER_SECONDS = 1.0
MOST_ATTEMPTS = 60


def main():
    run = find_run(sys.argv[1])
    wanted = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    before = float(sys.argv[3]) if len(sys.argv) > 3 else 12
    saved = yaml.safe_load((run / "config.yaml").read_text())
    config = yaml.safe_load((HERE / "train_screen" / "config.yaml").read_text())  # today's settings fill in anything an old run lacks
    config.update({key: value for key, value in saved.items() if key != "reward"})
    config["starts"] = dict(config["starts"], bank="")
    env = ScreenEnv(config)
    model = PPO.load(run / "model", device="cpu")
    model.set_random_seed(100)
    rate = env.emulator.frame_rate()
    recent = deque(maxlen=round(before * rate))  # the newest frames: picture and sound
    seen = None
    step_frames = env.emulator.step

    def step_and_keep(buttons=(), frames=1):
        for _ in range(frames):
            step_frames(buttons, 1)
            recent.append((beside(enlarged(env.emulator.screen(), ENLARGE), seen), env.emulator.audio().copy()))

    clips, where = [], []
    for attempt in range(MOST_ATTEMPTS):
        if len(clips) == wanted:
            break
        env.emulator.step = step_frames
        observation, _ = env.reset(seed=100 + attempt)
        env.emulator.step = step_and_keep
        recent.clear()
        while True:
            seen = model_view(observation, config.get("frames_seen"))
            action, _ = model.predict(observation, deterministic=False)
            observation, _, ended, stopped, info = env.step(action)
            if ended or stopped:
                break
        summary = info["episode_summary"]
        how = "fell" if summary["fell"] else "died by enemy hits" if summary["died"] else "did not die"
        print(f"attempt {attempt + 1}: {how}, {summary['ended_at']} pixels above the stage's start", flush=True)
        if summary["fell"]:
            for _ in range(round(AFTER_SECONDS * rate)):
                step_and_keep()
            clips.append(list(recent))
            where.append(summary["ended_at"])
    env.emulator.step = step_frames
    if not clips:
        raise SystemExit("no attempt ended in a fall")

    picture = clips[0][0][0]
    speakers = clips[0][0][1].shape[1]
    VIDEOS.mkdir(exist_ok=True)
    pictures_only, sound_only = VIDEOS / f"{run.name}-falls.pictures.mp4", VIDEOS / f"{run.name}-falls.sound.raw"
    out = VIDEOS / f"{run.name}-falls.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{picture.shape[1]}x{picture.shape[0]}", "-r", f"{rate:.4f}", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an", str(pictures_only)], stdin=subprocess.PIPE)
    frames = samples = 0
    per_frame = round(np.mean([len(heard) for clip in clips for _, heard in clip]))
    with open(sound_only, "wb") as sound:
        for clip in clips:
            gap = [(np.zeros_like(picture), np.zeros((per_frame, speakers), np.int16))] * round(GAP_SECONDS * rate)
            for shown, heard in clip + gap:
                encoder.stdin.write(shown.tobytes())
                sound.write(heard.astype("<i2").tobytes())
                frames += 1
                samples += len(heard)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg did not finish the video")
    true_rate = samples / (frames / rate)  # whatever makes the sound last as long as the pictures
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(pictures_only), "-f", "s16le", "-ar", str(round(true_rate)),
         "-ac", str(speakers), "-i", str(sound_only), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(out)], check=True)
    pictures_only.unlink()
    sound_only.unlink()
    print(f"saved {out}: {len(clips)} falls, at {where} pixels above the stage's start, {frames / rate:.0f} seconds")
    env.close()


if __name__ == "__main__":
    main()
