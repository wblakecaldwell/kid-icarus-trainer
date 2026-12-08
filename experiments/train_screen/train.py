"""Trains a player that sees the screen, on stages 1 and 2.

Run from the repository root:
    venv/bin/python -m experiments.train_screen.train MINUTES RUN_NAME [SETTING=VALUE ...]

Settings are in experiments/train_screen/config.yaml; any can be changed for one
run on the command line, for example workers=8 or reward.death=-5. One learner,
several game processes (D-001). Output goes to
experiments/train_screen/runs/NNN-RUN_NAME/, where NNN is the next experiment
number, given automatically (D-024). Git ignores it. It holds a copy of this
experiment's code as it was, the settings used,
progress.csv with one line per update, and the model, saved every half hour and
at the end. A training score is an experiment outcome; it sets no floor and is
not a result.
"""

import csv
import sys
import time
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from experiments.runs import new_run

HERE = Path(__file__).parent
SAVE_EVERY_SECONDS = 1800


def make_env(config):
    def build():
        from experiments.train_screen.env import ScreenEnv
        return ScreenEnv(config)
    return build


class Progress(BaseCallback):
    def __init__(self, seconds, out, frames_per_step):
        super().__init__()
        self.seconds, self.out, self.frames_per_step = seconds, out, frames_per_step
        self.episodes = []

    def _on_training_start(self):
        self.began = self.saved = time.time()
        self.file = open(self.out / "progress.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["minutes", "steps", "game_hours", "frames_per_second", "attempts", "mean_climb_pixels",
                              "best_climb_pixels", "share_died", "share_cleared", "cleared_stage_0", "cleared_stage_1",
                              "mean_health_at_clear", "mean_player_climb_pixels", "mean_new_blocks",
                              "share_touched_harp", "mean_hammers", "mean_drops_through_floor"])

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode_summary" in info:
                self.episodes.append(info["episode_summary"])
        return time.time() - self.began < self.seconds

    def _on_rollout_end(self):
        elapsed = time.time() - self.began
        frames = self.num_timesteps * self.frames_per_step
        recent, self.episodes = self.episodes, []
        row = [round(elapsed / 60, 2), self.num_timesteps, round(frames / 216000, 2), round(frames / elapsed), len(recent)]
        if recent:
            climbs = [e["climbed"] for e in recent]
            clears = [e for e in recent if e["cleared"]]
            row += [round(sum(climbs) / len(climbs)), max(climbs),
                    round(sum(e["died"] for e in recent) / len(recent), 2), round(len(clears) / len(recent), 3),
                    sum(e["stage"] == 0 for e in clears), sum(e["stage"] == 1 for e in clears),
                    round(sum(e["health_at_end"] for e in clears) / len(clears), 1) if clears else "",
                    round(sum(e["player_climbed"] for e in recent) / len(recent)),
                    round(sum(e["new_blocks"] for e in recent) / len(recent), 1),
                    round(sum(e.get("harps", 0) > 0 for e in recent) / len(recent), 3),
                    round(sum(e.get("hammers", 0) for e in recent) / len(recent), 2),
                    round(sum(e.get("drops", 0) for e in recent) / len(recent), 2)]
        else:
            row += ["", "", "", "", "", "", "", "", "", "", "", ""]
        self.writer.writerow(row)
        self.file.flush()
        if time.time() - self.saved > SAVE_EVERY_SECONDS:
            self.saved = time.time()
            self.model.save(self.out / "model")
            self.model.save(self.out / f"model_at_{round(elapsed / 60)}_minutes")

    def _on_training_end(self):
        self.file.close()


def main():
    minutes, name = float(sys.argv[1]), sys.argv[2]
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    for change in sys.argv[3:]:
        key, value = change.split("=", 1)
        target = config
        *path, last = key.split(".")
        for part in path:
            target = target[part]
        if last not in target:
            raise KeyError(f"no setting called {key}")
        target[last] = yaml.safe_load(value)
    out = new_run(HERE, name)
    print("this run is", out.name, flush=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config))

    envs = SubprocVecEnv([make_env(config) for _ in range(config["workers"])], start_method="spawn")
    model = PPO("MultiInputPolicy", envs, seed=config["seed"], device=config["device"], verbose=0, **config["ppo"])
    model.learn(total_timesteps=10 ** 12, callback=Progress(minutes * 60, out, config["frames_per_step"]))
    model.save(out / "model")
    envs.close()
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
