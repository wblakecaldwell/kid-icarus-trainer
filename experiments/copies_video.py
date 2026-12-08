"""Films two saved copies of one player on the real stage 1, side by side, attempt against attempt.

Run from the repository root:
    venv/bin/python -m experiments.copies_video RUN MINUTES MINUTES [attempts=3] [seed=100]

For example `16 270 300`: the copies saved at 270 and 300 minutes of training.
Each copy plays its first ATTEMPTS attempts from the very start of stage 1, as
experiments/play_real.py plays them (seeded, no learning; the stage-trained
players' rules for when an attempt ends). Then the attempts are played again
from their recorded buttons, both at once, frame for frame: the earlier copy
on the left, the later on the right, each with its minutes written over it.
When one attempt is over first, its side is black until the other's is. An
attempt cut off for no new height is shown until 5 seconds after its highest
point. Each replay must take Pit along the same path as the attempt it
replays, or the script stops. No sound: two games' sound at once is noise.

It writes ../videos/NNN-name-real-stage1-MINUTES-against-MINUTES.mp4, beside
the repository and outside git: footage of the game. Needs ffmpeg. Nothing is
judged and nothing is a result (D-003, D-006).
"""

import subprocess
import sys

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.fake_levels.gym_showcase import DOT, LETTERS
from experiments.play_real import AFTER_BEST_SECONDS, path_fingerprint, play, stage_env, where
from experiments.record_video import VIDEOS
from experiments.runs import find_run
from experiments.train_screen.preview_views import enlarged

ENLARGE, GAP, HEADER = 2, 16, 60
DIGITS = {
    "0": ".###.|#...#|#..##|#.#.#|##..#|#...#|.###.", "1": "..#..|.##..|..#..|..#..|..#..|..#..|.###.",
    "2": ".###.|#...#|....#|...#.|..#..|.#...|#####", "3": "####.|....#|....#|.###.|....#|....#|####.",
    "4": "...#.|..##.|.#.#.|#..#.|#####|...#.|...#.", "5": "#####|#....|####.|....#|....#|#...#|.###.",
    "6": ".###.|#....|#....|####.|#...#|#...#|.###.", "7": "#####|....#|...#.|..#..|.#...|.#...|.#...",
    "8": ".###.|#...#|#...#|.###.|#...#|#...#|.###.", "9": ".###.|#...#|#...#|.####|....#|....#|.###.",
    " ": ".....|.....|.....|.....|.....|.....|.....",
}


def lettering(words):
    """Capitals and digits as a grid of True and False, as gym_showcase.py letters the kinds' names."""
    shapes = dict(LETTERS, **DIGITS)
    rows = [[] for _ in range(7)]
    for letter in words.upper():
        for row, dots in zip(rows, shapes[letter].split("|")):
            row += [dot == "#" for dot in dots] + [False]
    return np.array(rows).repeat(DOT, axis=0).repeat(DOT, axis=1)


def frames_of(env, attempt, config):
    """Every frame of one attempt, played again from its buttons; stops early as play_real.py's films do."""
    rate, every = env.emulator.frame_rate(), config["frames_per_step"]
    last = attempt["choices"]
    if attempt["ended"].startswith("no new height"):
        last = min(last, attempt["best_at_choice"] + 1 + round(AFTER_BEST_SECONDS * rate / every))
    step_frames, shown = env.emulator.step, []

    def step_and_keep(buttons=(), frames=1):
        for _ in range(frames):
            step_frames(buttons, 1)
            shown.append(env.emulator.screen().copy())

    observation, _ = env.reset()
    path = []
    for index, action in enumerate(attempt["buttons"]):
        env.emulator.step = step_and_keep if index < last else step_frames
        observation, *_ = env.step(np.array(action))
        path.append(where(env))
        yield from shown
        shown.clear()
    env.emulator.step = step_frames
    if path_fingerprint(path) != attempt["path"]:
        raise RuntimeError(f"attempt {attempt['number']} played again from its buttons did not take Pit the same way")


def labelled(picture, words):
    out = np.zeros((HEADER + picture.shape[0], picture.shape[1], 3), np.uint8)
    out[HEADER:] = picture
    mark = lettering(words)
    top, left = (HEADER - mark.shape[0]) // 2, (picture.shape[1] - mark.shape[1]) // 2
    out[top:top + mark.shape[0], left:left + mark.shape[1]][mark] = 255
    return out


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    run, minutes = find_run(words[0]), words[1:3]
    how_many, seed = int(options.get("attempts", 3)), int(options.get("seed", 100))
    saved = yaml.safe_load((run / "config.yaml").read_text())
    env, config = stage_env(saved)   # one game: the emulator allows one in each process
    sides = []
    for when in minutes:
        model = PPO.load(run / f"model_at_{when}_minutes", device="cpu")
        model.set_random_seed(seed)
        attempts, _ = play(env, model, 0, how_many)
        sides.append((when, attempts))
    rate = env.emulator.frame_rate()
    # How long each attempt's film is, so that both sides of a pair can be made as long as the longer one.
    lengths = [[sum(1 for _ in frames_of(env, attempts[number], config)) for _, attempts in sides] for number in range(how_many)]
    blank = np.zeros_like(env.emulator.screen())
    parts = []
    for side, (when, attempts) in enumerate(sides):
        part = VIDEOS / f"{run.name}-{when}.side.mp4"
        encoder = None
        for number in range(how_many):
            longest = max(lengths[number]) + round(rate / 2)   # and half a second of black between attempts
            shown = 0
            for frame in list(frames_of(env, attempts[number], config)) + [blank] * (longest - lengths[number][side]):
                picture = labelled(enlarged(frame, ENLARGE), f"{when} MINUTES")
                if encoder is None:
                    encoder = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{picture.shape[1]}x{picture.shape[0]}", "-r", f"{rate:.4f}", "-i", "-",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(part)], stdin=subprocess.PIPE)
                encoder.stdin.write(picture.tobytes())
                shown += 1
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg did not finish a side")
        parts.append(part)
    out = VIDEOS / f"{run.name}-real-stage1-{minutes[0]}-against-{minutes[1]}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(parts[0]), "-i", str(parts[1]), "-filter_complex",
                    f"[0:v]pad=iw+{GAP}:ih:0:0[left];[left][1:v]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", str(out)], check=True)
    for part in parts:
        part.unlink()
    for number in range(how_many):
        print(f"attempt {number + 1}: " + "; ".join(f"{when} minutes got {attempts[number]['climbed']} pixels ({attempts[number]['ended']})"
                                                  for when, attempts in sides) + "; replays matched")
    total = sum(max(pair) + round(rate / 2) for pair in lengths)
    print(f"saved {out}: {total / rate / 60:.1f} minutes")
    env.close()


if __name__ == "__main__":
    main()
