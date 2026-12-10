"""Records three videos of a trained player playing, from the start of stage 1, with the game's sound.

Run from the repository root:
    venv/bin/python -m experiments.record_video RUN [MINUTES] [MODEL_FILE_NAME]

RUN is a run's number ("6") or its name; any saved player from either training
experiment can be recorded. One playthrough makes three files, frame for frame
the same moments (D-023), named after the run's folder:

- NNN-name-game.mp4: the game's own picture, every frame, enlarged three times;
- NNN-name-model-view.mp4: what the player was sent to choose the buttons
  being held, enlarged. In the "two" view that is the near view with the far
  view to its right, with the "been here" layer drawn
  over the far view in yellow. For a
  player that was sent the game's memory, it is the 2,048 memory numbers drawn
  as a grid of grey squares. It changes once every few frames, because that
  is how often the player looks. Of the last few pictures a player is sent,
  only the newest is drawn, and the two numbers a screen player is sent
  (health and stage) are not drawn;
- NNN-name-side-by-side.mp4: the two next to each other.

MINUTES defaults to 5, and is minutes of the game at its real speed. Buttons
are sampled from the player's preferences, as in training (seed 100). When an
attempt ends (death, a cleared stage, or no progress for a while) the picture
goes black and silent for half a second and the next attempt begins from the
stage start. Each video carries the sound the game made on each frame (D-022).
They are written to ../videos/, beside the repository and outside git, because
they are footage of the game. It needs the ffmpeg program to be installed.
Prints how each attempt ended. Nothing is judged.

The player is played with today's code, not the code it was trained with. A
copy of that is in the run's folder, under code/, for runs from 007 on.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.runs import find_run
from experiments.train_screen.preview_views import enlarged
from experiments.train_screen import enemy_list   # hit boxes drawn on the game picture (log run 101)

HERE = Path(__file__).parent
VIDEOS = HERE.parent.parent / "videos"
MEMORY_COLUMNS, MEMORY_ENLARGE = 64, 8
ENLARGE, GAP_SECONDS, GAP_PIXELS = 3, 0.5, 16
BACKGROUND, BEEN_HERE = 30, np.array([255, 220, 0])


# The map view (experiments/train_screen/block_map.py), drawn in colour: one square for each box. The colours are
# for people; the player is sent the layers. Under the map, one bar for each of the six numbers, in their order
# (inside his box across and up, his movement across and up, height above the screen's bottom, health): grey from
# the middle line to the right is above 0, to the left below 0. Pit's own box has a white square in it.
MAP_BOX = 24
MAP_COLOURS = {"nothing": (0, 0, 0), "solid": (200, 90, 40), "thin floor": (240, 170, 200), "door": (70, 110, 230),
               "stood here": (60, 200, 90), "off screen": (70, 70, 80)}


def map_picture(observation):
    from experiments.train_screen import block_map
    shown, numbers = observation["map"], observation["numbers"]
    rows, columns = shown.shape[1:]
    out = np.full((rows * MAP_BOX + 12 + 18 * len(numbers), columns * MAP_BOX, 3), BACKGROUND, np.uint8)
    for row in range(rows):
        for column in range(columns):
            colour = MAP_COLOURS["nothing"]
            for layer, name in enumerate(block_map.LAYERS):
                if shown[layer, row, column]:
                    colour = MAP_COLOURS[name]
            box = out[row * MAP_BOX:(row + 1) * MAP_BOX, column * MAP_BOX:(column + 1) * MAP_BOX]
            box[:] = (50, 50, 50)   # the lines between boxes
            box[1:, 1:] = colour
    top, left = block_map.PIT_ROW * MAP_BOX, block_map.PIT_COLUMN * MAP_BOX
    out[top + 6:top + MAP_BOX - 5, left + 7:left + MAP_BOX - 6] = 255
    if "entities" in observation:  # obs_version 2/3: stage-agnostic entity set (first 7 cols: present, across, down, vx, vy, is_heart, is_hostile)
        from experiments.train_screen import enemy_list
        for row_ent in np.asarray(observation["entities"]):
            present, across, down, _vx, _vy, is_heart, _is_hostile = row_ent[:7]
            if present < 0.5:
                continue
            x = int(left + MAP_BOX / 2 + across * 128 / 16 * MAP_BOX) % (columns * MAP_BOX)
            y = int(top + MAP_BOX / 2 + down * 120 / 16 * MAP_BOX)
            half_x = int(enemy_list.HIT_ACROSS / 2 / 16 * MAP_BOX)
            half_y = int(enemy_list.HIT_DOWN / 2 / 16 * MAP_BOX)
            colour = (40, 220, 40) if is_heart > 0.5 else (230, 40, 40)
            if half_y <= y < rows * MAP_BOX - half_y:
                out[y - half_y:y + half_y, max(0, x - half_x):x + half_x][[0, -1], :] = colour
                out[y - half_y:y + half_y, max(0, x - half_x):x + half_x][:, [0, -1]] = colour
    elif "enemies" in observation:   # obs_version 1 enemy list
        from experiments.train_screen import enemy_list
        listed = np.asarray(observation["enemies"]).reshape(enemy_list.MOST, -1)
        heart = (5 + enemy_list.KINDS_BY_VERSION[2].index(enemy_list.HEART)) if listed.shape[1] == enemy_list.each(2) else None
        for present, across, down, *rest in listed:
            if present < 0.5:
                continue
            x = int(left + MAP_BOX / 2 + across * 128 / 16 * MAP_BOX) % (columns * MAP_BOX)
            y = int(top + MAP_BOX / 2 + down * 120 / 16 * MAP_BOX)
            half_x = int(enemy_list.HIT_ACROSS / 2 / 16 * MAP_BOX)
            half_y = int(enemy_list.HIT_DOWN / 2 / 16 * MAP_BOX)
            colour = (40, 220, 40) if heart is not None and rest[heart - 3] > 0.5 else (230, 40, 40)   # hearts green (log run 118)
            if half_y <= y < rows * MAP_BOX - half_y:   # the enemy's hit box, as on the game picture
                out[y - half_y:y + half_y, max(0, x - half_x):x + half_x][[0, -1], :] = colour
                out[y - half_y:y + half_y, max(0, x - half_x):x + half_x][:, [0, -1]] = colour
    middle = out.shape[1] // 2
    for index, value in enumerate(numbers):
        top = rows * MAP_BOX + 12 + 18 * index
        out[top:top + 12, middle - 1:middle + 1] = 200
        length = int(round(float(value) * (middle - 8)))
        first, last = sorted((middle, middle + length))
        out[top + 2:top + 10, first:last] = 160
    return out


def model_view(observation, frames_seen):
    """What the player was sent, as one picture: rows by columns by red, green, blue."""
    if isinstance(observation, dict) and "map" in observation:
        return map_picture(observation)
    if not isinstance(observation, dict):  # the game's memory: one grey square for each number
        grid = (observation * 255).astype(np.uint8).reshape(-1, MEMORY_COLUMNS)
        return enlarged(np.stack([grid] * 3, axis=2), MEMORY_ENLARGE)
    if "near" in observation:
        rows = observation["near"].shape[1]
        near = enlarged(observation["near"][-3:].transpose(1, 2, 0), 3 if rows <= 128 else 2)   # the wide-full view is twice as tall
        grey, been = observation["far"][frames_seen - 1], observation["far"][frames_seen]
        far = np.stack([grey] * 3, axis=2).astype(float)
        far[been > 0] = 0.5 * far[been > 0] + 0.5 * BEEN_HERE
        far = enlarged(far.astype(np.uint8), 5)
        out = np.full((max(near.shape[0], far.shape[0]), near.shape[1] + GAP_PIXELS + far.shape[1], 3),
                      BACKGROUND, np.uint8)
        top = (out.shape[0] - near.shape[0]) // 2
        out[top:top + near.shape[0], :near.shape[1]] = near
        top = (out.shape[0] - far.shape[0]) // 2
        out[top:top + far.shape[0], near.shape[1] + GAP_PIXELS:] = far
        return out
    layers = observation["screen"].shape[0] // frames_seen
    newest = observation["screen"][-layers:].transpose(1, 2, 0)
    return enlarged(np.repeat(newest, 3, axis=2) if layers == 1 else newest, 3)


def beside(game, view):
    """The game's picture and the player's, next to each other, the shorter one centred."""
    height = max(game.shape[0], view.shape[0])
    out = np.full((height, game.shape[1] + GAP_PIXELS + view.shape[1], 3), BACKGROUND, np.uint8)
    top = (height - game.shape[0]) // 2
    out[top:top + game.shape[0], :game.shape[1]] = game
    top = (height - view.shape[0]) // 2
    out[top:top + view.shape[0], game.shape[1] + GAP_PIXELS:] = view
    return out


def main():
    run = find_run(sys.argv[1])
    name, experiment = run.name, run.parent.parent
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 5
    saved = yaml.safe_load((run / "config.yaml").read_text())
    if experiment.name == "train_height":  # the players that were sent the game's memory
        from experiments.train_height.env import ClimbEnv
        config = dict(saved, snapshots="")
        env = ClimbEnv(config)
    elif experiment.name == "train_gym":  # the players trained on made-up levels; every attempt from a level's true start
        from experiments.train_gym.env import GymEnv
        config = dict(saved, starts=dict(saved["starts"], true_start_share=1.0))
        env = GymEnv(config)
    else:
        from experiments.train_screen.env import ScreenEnv
        config = yaml.safe_load((experiment / "config.yaml").read_text())  # today's settings fill in anything an old run lacks
        config.update({key: value for key, value in saved.items() if key != "reward"})
        if "view" not in saved:
            config["view"] = {"style": "plain"}
        config["starts"] = dict(config["starts"], bank="")
        env = ScreenEnv(config)
    model = PPO.load(run / (sys.argv[3] if len(sys.argv) > 3 else "model"), device="cpu")
    model.set_random_seed(100)
    observation, _ = env.reset(seed=100)

    def climbed():
        """How far Pit himself is above where this attempt began, at his best. In the gym: the furthest floor he has stood on."""
        if hasattr(env, "pay"):
            return env.pay.reached
        return env.best_altitude - env.first_altitude if hasattr(env, "best_altitude") else env.best - env.first

    rate = env.emulator.frame_rate()
    sound_rate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    VIDEOS.mkdir(exist_ok=True)
    seen = model_view(observation, config.get("frames_seen"))
    first = {"game": enlarged(env.emulator.screen(), ENLARGE), "model-view": seen}
    first["side-by-side"] = beside(first["game"], seen)
    encoders = {}
    for kind, picture in first.items():
        if picture.shape[0] % 2 or picture.shape[1] % 2:
            raise ValueError(f"the {kind} picture is {picture.shape[1]} by {picture.shape[0]}; both must be even")
        encoders[kind] = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{picture.shape[1]}x{picture.shape[0]}", "-r", f"{rate:.4f}", "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an", str(VIDEOS / f"{name}-{kind}.pictures.mp4")],
            stdin=subprocess.PIPE)
    sound_only = VIDEOS / f"{name}.sound.raw"
    sound = open(sound_only, "wb")
    wanted, written, samples, silence_owed = round(minutes * 60 * rate), 0, 0, 0.0

    def write(game, view, heard=None):
        """One frame of all three videos, and its sound, or silence to keep sound and pictures in step."""
        nonlocal written, samples, silence_owed
        if written >= wanted:
            return
        game = enlarged(game, ENLARGE)
        for kind, picture in (("game", game), ("model-view", view), ("side-by-side", beside(game, view))):
            encoders[kind].stdin.write(picture.tobytes())
        written += 1
        if heard is None:
            silence_owed += sound_rate / rate  # a frame's worth of sound, which is not a whole number of samples
            heard = np.zeros((int(silence_owed), speakers), np.int16)
            silence_owed -= len(heard)
        sound.write(heard.astype("<i2").tobytes())
        samples += len(heard)

    # Every frame the game shows goes into the videos, not only the one in four the player is shown.
    # Beside each frame goes what the player was sent when it chose the buttons now being held.
    step_frames = env.emulator.step

    def step_and_record(buttons=(), frames=1):
        for _ in range(frames):
            step_frames(buttons, 1)
            write(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), seen, env.emulator.audio())

    env.emulator.step = step_and_record
    attempt = 1
    while written < wanted:
        seen = model_view(observation, config.get("frames_seen"))
        action, _ = model.predict(observation, deterministic=False)
        observation, _, ended, stopped, info = env.step(action if action.ndim else int(action))
        best = climbed()
        if ended or stopped:
            summary = info["episode_summary"]
            if "ended" in summary:  # a gym level
                print(f"attempt {attempt}: {summary['kind']} seed {summary['seed']}: ended by '{summary['ended']}' after "
                      f"{summary['steps'] * config['frames_per_step'] / rate:.0f} seconds, on floor {summary['reached']} "
                      f"of {summary['floors'] - 1}", flush=True)
            else:
                how = ("died" if summary["died"] else "cleared the stage" if summary.get("cleared")
                       else "stopped making progress")
                print(f"attempt {attempt}: {how} after {summary['steps'] * config['frames_per_step'] / rate:.0f} seconds; "
                      f"Pit got {best} pixels above where he started", flush=True)
            for _ in range(round(GAP_SECONDS * rate)):
                write(np.zeros_like(env.emulator.screen()), np.zeros_like(seen))
            env.emulator.step = step_frames
            observation, _ = env.reset()
            env.emulator.step = step_and_record
            attempt += 1
    print(f"the videos end part-way through attempt {attempt}, with Pit "
          + (f"on floor {climbed()}" if hasattr(env, "pay") else f"{climbed()} pixels above where he started"))
    sound.close()
    # Put the sound with each set of pictures. Its true rate is whatever makes it last as long as they do.
    true_rate = samples / (written / rate)
    for kind, encoder in encoders.items():
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg did not finish the {kind} video")
        pictures_only, out = VIDEOS / f"{name}-{kind}.pictures.mp4", VIDEOS / f"{name}-{kind}.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(pictures_only), "-f", "s16le", "-ar", str(round(true_rate)),
             "-ac", str(speakers), "-i", str(sound_only), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
             str(out)], check=True)
        pictures_only.unlink()
        print("saved", out)
    sound_only.unlink()
    print(f"{written / rate / 60:.1f} minutes each; sound at {true_rate:.0f} samples a second, "
          f"the emulator says {sound_rate:.0f}")
    env.close()


if __name__ == "__main__":
    main()
