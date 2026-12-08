"""Puts a gym-trained player on the real stage 1, from its start, for a set time by the clock, and films its best attempts.

Run from the repository root:
    venv/bin/python -m experiments.play_real RUN [copy=model_at_390_minutes] [minutes=5 | attempts=50] [seed=100] [film=no] [start_door=solid] [stage=2]
    venv/bin/python -m experiments.play_real RUN copies=all [attempts=50] [seed=100] [stage=2]

stage=2 plays stage 2 from its start, the stage a player is judged on and never trained on (D-040, log run 120);
its files are named real-stage2 in place of real-stage1.

RUN is a gym run's number ("16") or its name. The copy of the player named
plays attempts from the very start of stage 1, one after another, as fast as
the game runs, until MINUTES by the clock have passed; an attempt still going
then is stopped there. Its buttons are sampled from its preferences, with the
random draws seeded, so the same copy and seed play the same way.

With attempts=N it plays exactly N attempts instead, however long they take:
a fixed measure, the same for every player, and it prints the median and best
height and how the attempts ended. Its files are named -attempts-N; film=no
skips the video.

With copies=all, every saved copy of the run plays the same fixed number of
attempts (50 unless told otherwise), each copy in its own process, with no
video; it prints one line per copy and writes real-stage1-copies.csv in the
run's folder: the copy, its minutes, and each attempt's height and ending.

Nothing learns: the player only chooses buttons, and nothing is written to its
folder. The stage is run as the stage-trained players met it
(experiments/train_screen/env.py): an attempt ends at a death, at the end of the
stage, or after 40 seconds of game time with no new height. Pit is shown what
the gym showed him: the near and far pictures and the "been here" layer.

Each attempt's buttons are kept, so chosen attempts can be played again frame
for frame. The highlights are three, chosen to show the range: the attempt in
which Pit got highest, the highest one that ended in a death (if any did), and
a typical one, nearest the middle height (the median). Ties go to the earliest.
Each is played again from its
recorded buttons, and the script stops if the replay does not reach the same
height, end the same way and take Pit along the same path (a fingerprint
of his position, height, health and status after every choice). They are filmed with sound, the game beside what
the player was sent, half a second of black between them. An attempt cut off
for no new height is shown until 5 seconds after his highest point.

Writes, beside the repository and outside git, because they are footage of the
game: ../videos/NNN-name-real-stage1-highlights.mp4, and
NNN-name-real-stage1-attempts.json with every attempt and its buttons. Needs
ffmpeg. Nothing is judged and nothing is a result (D-003, D-006).
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.record_video import ENLARGE, GAP_SECONDS, HERE, VIDEOS, beside, model_view
from experiments.runs import find_run
from experiments.train_screen.env import ScreenEnv
from experiments.train_screen.preview_views import enlarged
from experiments.train_screen import enemy_list   # hit boxes drawn on the game picture (log run 101)

AFTER_BEST_SECONDS = 5


def stage_env(saved):
    """The stage as the stage-trained players met it, showing what this gym player was shown."""
    config = yaml.safe_load((HERE / "train_screen" / "config.yaml").read_text())
    for key in ("view", "frames_seen", "buttons", "frames_per_step"):
        config[key] = saved[key]
    config["starts"] = dict(config["starts"], bank="", stage=saved.get("judge_stage", 1))   # every attempt from the very start
    return ScreenEnv(config), config


def path_fingerprint(path):
    """A fingerprint of where Pit was after every choice: position, height, health, status and stage.

    Not of the saved game: a saved game also holds something that is not play and differs each time the same
    buttons are played again (seen on 2026-10-15: the same attempt, played twice, gave the same path and two
    different saved games)."""
    return hashlib.sha256(json.dumps(path).encode()).hexdigest()


def where(env):
    reading = env.reading
    return [reading.x, reading.y, reading.height, reading.health, str(reading.status), reading.stage]


def how_it_ended(summary):
    return "died" if summary["died"] else "cleared the stage" if summary["cleared"] else "no new height for 40 seconds"


def play(env, model, seconds, how_many=None):
    """Attempts from the start until the clock runs out, or exactly how_many. Gives one record for each, with the buttons."""
    attempts, began = [], time.time()
    while (len(attempts) < how_many) if how_many else (time.time() - began < seconds):
        observation, _ = env.reset()
        chosen, heights, path, ended = [], [], [], None
        while ended is None:
            action, _ = model.predict(observation, deterministic=False)
            chosen.append(np.asarray(action).tolist())
            observation, _, done, stopped, info = env.step(action)
            heights.append(env.best_altitude - env.first_altitude)
            path.append(where(env))
            if done or stopped:
                ended = how_it_ended(info["episode_summary"])
            elif not how_many and time.time() - began >= seconds:
                ended = "stopped by the clock"
        attempts.append({"number": len(attempts) + 1, "ended": ended, "climbed": heights[-1], "path": path_fingerprint(path),
                         "best_at_choice": int(np.argmax(heights)), "choices": len(chosen), "buttons": chosen})
        print(f"attempt {len(attempts)}: {ended} after {len(chosen) * env.config['frames_per_step'] / 60:.0f} seconds of play; "
              f"Pit got {heights[-1]} pixels above where he started", flush=True)
    return attempts, time.time() - began


def highlights(attempts):
    """The highest attempt, the highest that ended in a death, and the one nearest the median height; each once."""
    highest = max(attempts, key=lambda attempt: attempt["climbed"])
    deaths = [attempt for attempt in attempts if attempt["ended"] == "died"]
    middle = sorted(attempt["climbed"] for attempt in attempts)[len(attempts) // 2]
    typical = min(attempts, key=lambda attempt: abs(attempt["climbed"] - middle))
    chosen = [highest] + ([max(deaths, key=lambda attempt: attempt["climbed"])] if deaths else []) + [typical]
    for attempt in chosen:
        print(f"chosen: attempt {attempt['number']}, {attempt['climbed']} pixels, {attempt['ended']}", flush=True)
    return [attempt for index, attempt in enumerate(chosen) if attempt not in chosen[:index]]


def film(env, config, attempts, out):
    """Play the attempts again from their buttons, every frame, with sound, into one video."""
    rate, frames_per_step = env.emulator.frame_rate(), config["frames_per_step"]
    sound_rate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    step_frames, encoder, sound_path = env.emulator.step, None, out.with_suffix(".sound.raw")
    pictures_path = out.with_suffix(".pictures.mp4")
    sound, counts = open(sound_path, "wb"), {"frames": 0, "samples": 0, "owed": 0.0}
    seen = None

    def write(game, view, heard=None):
        nonlocal encoder
        picture = beside(enlarged(game, ENLARGE), view)
        if encoder is None:
            encoder = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{picture.shape[1]}x{picture.shape[0]}", "-r", f"{rate:.4f}", "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an", str(pictures_path)], stdin=subprocess.PIPE)
        encoder.stdin.write(picture.tobytes())
        counts["frames"] += 1
        if heard is None:
            counts["owed"] += sound_rate / rate
            heard = np.zeros((int(counts["owed"]), speakers), np.int16)
            counts["owed"] -= len(heard)
        sound.write(heard.astype("<i2").tobytes())
        counts["samples"] += len(heard)

    def step_and_record(buttons=(), frames=1):
        for _ in range(frames):
            step_frames(buttons, 1)
            write(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), seen, env.emulator.audio())

    for attempt in attempts:
        env.emulator.step = step_frames
        observation, _ = env.reset()
        env.emulator.step = step_and_record
        last = attempt["choices"]
        if attempt["ended"].startswith("no new height"):
            last = min(last, attempt["best_at_choice"] + 1 + round(AFTER_BEST_SECONDS * rate / frames_per_step))
        summary, path = None, []
        for index, action in enumerate(attempt["buttons"]):
            seen = model_view(observation, config["frames_seen"])
            if index >= last:   # past what is shown: played on unfilmed, so the replay can still be checked to its end
                env.emulator.step = step_frames
            observation, _, done, stopped, info = env.step(np.array(action))
            path.append(where(env))
            if done or stopped:
                summary = info["episode_summary"]
        climbed = env.best_altitude - env.first_altitude
        ended = how_it_ended(summary) if summary else "stopped by the clock"
        same_path = path_fingerprint(path) == attempt["path"]
        if climbed != attempt["climbed"] or ended != attempt["ended"] or not same_path:
            raise RuntimeError(f"attempt {attempt['number']} played again from its buttons got {climbed} pixels and "
                               f"'{ended}', against {attempt['climbed']} and '{attempt['ended']}', and Pit's path "
                               f"{'is' if same_path else 'is not'} the same: the replay is not the attempt")
        env.emulator.step = step_frames
        for _ in range(round(GAP_SECONDS * rate)):
            write(np.zeros_like(env.emulator.screen()), np.zeros_like(seen))
        print(f"filmed attempt {attempt['number']}: {climbed} pixels, {ended}; the replay matched", flush=True)
    sound.close()
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg did not finish the pictures")
    true_rate = counts["samples"] / (counts["frames"] / rate)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(pictures_path), "-f", "s16le", "-ar", str(round(true_rate)),
                    "-ac", str(speakers), "-i", str(sound_path), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(out)],
                   check=True)
    pictures_path.unlink()
    sound_path.unlink()
    return counts["frames"] / rate


def one_copy(task):
    """In its own process: a fixed number of attempts by one copy. Gives (copy, [(height, ending), ...])."""
    import torch
    torch.set_num_threads(1)
    run, copy, how_many, seed, stage = task
    from pathlib import Path
    saved = yaml.safe_load((Path(run) / "config.yaml").read_text())
    saved["judge_stage"] = stage
    env, _ = stage_env(saved)
    model = PPO.load(Path(run) / copy, device="cpu")
    model.set_random_seed(seed)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):   # the attempt lines of every copy at once would be unreadable
        attempts, _ = play(env, model, 0, how_many)
    env.close()
    return copy, [(attempt["climbed"], attempt["ended"]) for attempt in attempts]


def every_copy(run, how_many, seed, stage=1):
    import csv
    import multiprocessing
    import re
    def minutes(path):
        found = re.search(r"model_at_(\d+)_minutes", path.name)
        return int(found.group(1)) if found else None
    copies = sorted(run.glob("model_at_*_minutes.zip"), key=minutes) + [run / "model.zip"]
    tasks = [(str(run), path.stem, how_many, seed, stage) for path in copies]
    with multiprocessing.get_context("spawn").Pool(min(len(tasks), 8)) as workers:
        results = workers.map(one_copy, tasks)
    print(f"real stage {stage}, {how_many} attempts from its start for each copy, seed {seed}; heights in pixels"
          + (" (the stage is about 2,635)" if stage == 1 else ""))
    print(f"{'copy':>22} {'median':>7} {'best':>6} {'above 250':>10} {'deaths':>7}")
    with open(run / f"real-stage{stage}-copies.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["copy", "minutes", "attempt", "climbed", "ended"])
        for copy, attempts in results:
            heights = sorted(height for height, _ in attempts)
            print(f"{copy:>22} {heights[len(heights) // 2]:>7} {heights[-1]:>6} {sum(height > 250 for height in heights):>10} "
                  f"{sum(ended == 'died' for _, ended in attempts):>7}")
            for number, (height, ended) in enumerate(attempts, 1):
                writer.writerow([copy, minutes(Path(copy)) if minutes(Path(copy)) is not None else "end", number, height, ended])
    print("saved", run / f"real-stage{stage}-copies.csv")


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    run = find_run(words[0])
    if options.get("copies") == "all":
        every_copy(run, int(options.get("attempts", 50)), int(options.get("seed", 100)), int(options.get("stage", 1)))
        return
    copy = options.get("copy", "model_at_390_minutes")
    saved = yaml.safe_load((run / "config.yaml").read_text())
    saved["judge_stage"] = int(options.get("stage", 1))   # stage=2: the stage he is judged on and never trained on (D-040)
    if "start_door" in options:   # the map view only: show the start door as "solid" (block_map.py, log run 78)
        saved["view"] = dict(saved["view"], start_door=options["start_door"])
    env, config = stage_env(saved)
    model = PPO.load(run / copy, device="cpu")
    model.set_random_seed(int(options.get("seed", 100)))
    how_many = int(options["attempts"]) if "attempts" in options else None
    attempts, took = play(env, model, float(options.get("minutes", 5)) * 60, how_many)
    VIDEOS.mkdir(exist_ok=True)
    stem = f"{run.name}-real-stage{saved['judge_stage']}" + (f"-{copy}" if "copy" in options else "") + (f"-attempts-{how_many}" if how_many else "") \
        + (f"-start-door-{options['start_door']}" if "start_door" in options else "")
    record = {"run": run.name, "copy": copy, "seed": int(options.get("seed", 100)), "seconds_by_the_clock": round(took, 1),
              "attempts": attempts}
    (VIDEOS / f"{stem}-attempts.json").write_text(json.dumps(record))
    print(f"played {len(attempts)} attempts in {took:.0f} seconds by the clock; best {max(a['climbed'] for a in attempts)} pixels"
          + (" (stage 1 is about 2,635 pixels tall)" if saved["judge_stage"] == 1 else ""), flush=True)
    heights = sorted(attempt["climbed"] for attempt in attempts)
    endings = {how: sum(attempt["ended"] == how for attempt in attempts) for how in sorted({a["ended"] for a in attempts})}
    print(f"median height {heights[len(heights) // 2]} pixels, best {heights[-1]}; " + ", ".join(f"{how}: {count}" for how, count in endings.items()), flush=True)
    if options.get("film") == "no":
        env.close()
        return
    best = highlights(attempts)
    out = VIDEOS / f"{stem}-highlights.mp4"
    length = film(env, config, best, out)
    print(f"saved {out}: {len(best)} attempts, {length / 60:.1f} minutes")
    env.close()


if __name__ == "__main__":
    main()
