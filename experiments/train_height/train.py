"""First training experiment: PPO learning to climb stage 1-1.

Run from the repository root:
    venv/bin/python -m experiments.train_height.train BUDGET RUN_NAME [SETTING=VALUE ...]

BUDGET is a number of minutes, or a number of steps written like 3500000steps.
Settings are in experiments/train_height/config.yaml; any of them can be changed
for one run on the command line, for example ppo.ent_coef=0.05 or
stall_step_limit=150. The settings actually used are saved with the run. One learner, several game
processes (D-001). Output goes to experiments/train_height/runs/RUN_NAME/, which
git ignores. A score from a training run is an experiment outcome; it sets no
floor and is not a result.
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


def make_env(config):
    def build():
        from experiments.train_height.env import ClimbEnv
        return ClimbEnv(config)
    return build


class Progress(BaseCallback):
    """Stops after a time budget, and writes one line per update."""

    def __init__(self, seconds, steps, path, frames_per_step):
        super().__init__()
        self.seconds, self.steps, self.path, self.frames_per_step = seconds, steps, path, frames_per_step
        self.episodes = []

    def _on_training_start(self):
        self.began = time.time()
        self.file = open(self.path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["minutes", "steps", "game_hours", "frames_per_second", "episodes",
                              "mean_climb_pixels", "best_climb_pixels", "share_died"])

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode_summary" in info:
                self.episodes.append(info["episode_summary"])
        return time.time() - self.began < self.seconds and self.num_timesteps < self.steps

    def _on_rollout_end(self):
        elapsed = time.time() - self.began
        frames = self.num_timesteps * self.frames_per_step
        recent, self.episodes = self.episodes, []
        row = [round(elapsed / 60, 2), self.num_timesteps, round(frames / 216000, 2), round(frames / elapsed)]
        if recent:
            climbs = [e["climbed"] for e in recent]
            row += [len(recent), round(sum(climbs) / len(climbs)), max(climbs),
                    round(sum(e["died"] for e in recent) / len(recent), 2)]
        else:
            row += [0, "", "", ""]
        self.writer.writerow(row)
        self.file.flush()
        print(*row, flush=True)

    def _on_training_end(self):
        self.file.close()


def main():
    budget, name = sys.argv[1], sys.argv[2]
    steps = int(budget[:-5]) if budget.endswith("steps") else float("inf")
    seconds = float("inf") if budget.endswith("steps") else float(budget) * 60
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
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config))

    envs = SubprocVecEnv([make_env(config) for _ in range(config["workers"])], start_method="spawn")
    ppo = dict(config["ppo"])
    arch = ppo.pop("net_arch")
    model = PPO("MlpPolicy", envs, seed=config["seed"], device="cpu", verbose=0,
                policy_kwargs={"net_arch": arch}, **ppo)
    print("minutes steps game_hours frames_per_second episodes mean_climb best_climb share_died")
    model.learn(total_timesteps=10 ** 12, callback=Progress(seconds, steps, out / "progress.csv", config["frames_per_step"]))
    model.save(out / "model")
    envs.close()
    print("saved", out)


if __name__ == "__main__":
    main()
