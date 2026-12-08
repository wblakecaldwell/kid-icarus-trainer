"""Shows a trained player playing live in a window, from the start of stage 1.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.watch_player RUN_NAME [SECONDS] [MODEL_FILE_NAME]

SECONDS defaults to 120; closing the window ends it sooner. Buttons are sampled
from the player's preferences, as in training. When an attempt ends (death, a
cleared stage, or no progress for a while) the next begins from the stage
start. The title bar shows the attempt, the buttons being held and the state
reader's readings. There is no sound. Nothing is recorded or judged.
"""

import sys
import time
from pathlib import Path

import yaml
from stable_baselines3 import PPO

from experiments.runs import find_run
from experiments.train_screen.env import ScreenEnv
from src.constants import constant

HERE = Path(__file__).parent


def main():
    import pyglet

    run = find_run(sys.argv[1])  # a run's number, or its name
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120
    config = yaml.safe_load((HERE / "config.yaml").read_text())  # today's settings fill in anything an old run lacks
    saved = yaml.safe_load((run / "config.yaml").read_text())
    config.update({key: value for key, value in saved.items() if key != "reward"})
    config.setdefault("view", {"style": "plain"})
    if "view" not in saved:
        config["view"] = {"style": "plain"}
    config["starts"] = dict(config["starts"], bank="")
    model = PPO.load(run / (sys.argv[3] if len(sys.argv) > 3 else "model"), device="cpu")
    env = ScreenEnv(config)
    state = {"observation": env.reset(seed=0)[0], "attempt": 1, "held": (), "ended": []}

    height, width, _ = env.emulator.screen().shape
    scale = constant("watch_window_scale")
    window = pyglet.window.Window(width * scale, height * scale, caption="Trained player")
    step_seconds = config["frames_per_step"] / env.emulator.frame_rate()
    began = time.perf_counter()

    def update(_):
        if time.perf_counter() - began > seconds:
            pyglet.app.exit()
            return
        action, _ = model.predict(state["observation"], deterministic=False)
        state["held"] = env.held(action)
        state["observation"], _, ended, stopped, info = env.step(action)
        window.set_caption(f"attempt {state['attempt']}  |  {'+'.join(state['held']) or 'nothing':9s}  |  "
                           f"{env.reading.describe()}")
        if ended or stopped:
            summary = info["episode_summary"]
            how = "died" if summary["died"] else "cleared the stage" if summary["cleared"] else "stopped making progress"
            line = (f"attempt {state['attempt']}: {how} after {summary['steps'] * config['frames_per_step'] / 60:.0f} "
                    f"seconds of game time; Pit got {env.best_altitude - 70} pixels above where he started")
            print(line, flush=True)
            state["ended"].append(line)
            state["observation"] = env.reset()[0]
            state["attempt"] += 1

    @window.event
    def on_draw():
        window.clear()
        frame = env.emulator.screen()
        pyglet.image.ImageData(width, height, "RGB", frame.tobytes(), pitch=-width * 3).blit(
            0, 0, width=window.width, height=window.height)

    pyglet.clock.schedule_interval(update, step_seconds)
    pyglet.app.run()
    print(f"watched {time.perf_counter() - began:.0f} seconds; attempts finished: {len(state['ended'])}; "
          f"in the unfinished attempt Pit is {env.best_altitude - 70} pixels above where he started")
    env.close()


if __name__ == "__main__":
    main()
