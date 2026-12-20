"""Trains a player in the gym: made-up levels only (D-026).

Run from the repository root:
    venv/bin/python -m experiments.train_gym.train MINUTES RUN_NAME pool=POOL_NAME [SETTING=VALUE ...]

Settings are in experiments/train_gym/config.yaml; any can be changed for one
run on the command line, for example workers=8 or starts.true_start_share=1.0.
The levels come from the pool named, which pool.py makes just before the run.
Every run starts as a fresh player unless `from=` is set, so a training pool may be reused;
a pool kept for checks or testing is refused. One learner, several game processes. Output goes
to experiments/train_gym/runs/NNN-RUN_NAME/, where NNN is the next experiment
number, given automatically (D-024). Git ignores it. It holds a copy of this
experiment's code as it was, the settings used, progress.csv with one line per
update, attempts.csv with one line per attempt (what graph.py draws from), and
the model, saved every half hour and at the end. A training score
is an experiment outcome; it sets no floor and is not a result.
"""

import csv
import os
import signal
import sys
import time
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from experiments.pause_training import default_pause_file, wait_while_paused
from experiments.runs import new_run
from experiments.train_gym.pay import DOOR, FELL, TIME, order_problems, real_stage_problems
from experiments.train_gym.pool import claim_pools, read_ledger, write_ledger

HERE = Path(__file__).parent
SAVE_EVERY_SECONDS = 1800
# One line of attempts.csv: when the attempt ended, in minutes from the start of training, then what the environment says of it.
ATTEMPT_COLUMNS = ["minutes", "kind", "seed", "began_at", "reached", "floors", "ended", "health_lost", "steps",
                   "enemies", "kills", "battle", "hearts"]   # enemies 1 when switched on in that attempt, kills counted by the score (log run 101);
                                                 # battle 1 when the attempt was a battle (log run 116), 2 in the nose room
                                                 # (log run 117); hearts: times the heart count went up (log run 118)


def make_env(config):
    def build():
        from experiments.train_gym.env import GymEnv
        return GymEnv(config)
    return build


def save_model_atomic(model, target):
    """Save an SB3 model via a temporary zip file and atomic rename so interrupts never leave a partial file."""
    target = Path(target)
    final_path = target if target.suffix == ".zip" else target.with_suffix(target.suffix + ".zip")
    tmp_path = final_path.with_name(f".{final_path.name}.tmp.zip")
    model.save(tmp_path)
    os.replace(tmp_path, final_path)


class Progress(BaseCallback):
    def __init__(self, seconds, out, frames_per_step, kinds, save_every_seconds=SAVE_EVERY_SECONDS,
                 lr_start=None, lr_end=0.0, critic_warmup_rollouts=0, stop_flag=None,
                 pause_file=None, pause_poll_seconds=0.5):
        super().__init__()
        self.seconds, self.out, self.frames_per_step, self.kinds = seconds, out, frames_per_step, kinds
        self.save_every_seconds = save_every_seconds
        self.lr_start, self.lr_end = lr_start, lr_end
        self.critic_warmup_rollouts = int(critic_warmup_rollouts)
        self.stop_flag = stop_flag if stop_flag is not None else {"requested": False}
        self.pause_file = Path(pause_file) if pause_file is not None else default_pause_file()
        self.pause_poll_seconds = float(pause_poll_seconds)
        self.total_paused_seconds = 0.0
        self._step_calls = 0
        self.rollout_count = 0
        self._critic_only = False
        self.episodes = []
        self.file = None
        self.attempts_file = None

    def _flush_logs(self):
        if self.file is not None and not self.file.closed:
            self.file.flush()
        if self.attempts_file is not None and not self.attempts_file.closed:
            self.attempts_file.flush()

    def _maybe_pause(self):
        paused = wait_while_paused(
            self.pause_file,
            stop_flag=self.stop_flag,
            poll_seconds=self.pause_poll_seconds,
            label="train",
            on_pause=self._flush_logs,
        )
        if paused > 0.0:
            self.began += paused
            self.saved += paused
            self.total_paused_seconds += paused
        return paused

    def _set_critic_only(self, enabled):
        self._critic_only = enabled
        n_train = 0
        for name, param in self.model.policy.named_parameters():
            trainable = (not enabled) or ("value_net" in name)
            param.requires_grad = trainable
            if trainable:
                n_train += param.numel()
        lr = max(self.lr_start or 3e-4, 3e-4) if enabled else (self.lr_start or 2.5e-4)
        self.model.lr_schedule = lambda _, cur=lr: cur
        for pg in self.model.policy.optimizer.param_groups:
            pg["lr"] = lr
        mode = f"critic-only warmup ({self.critic_warmup_rollouts} rollouts, lr={lr:.1e})" if enabled else f"full PPO unfreeze (lr={lr:.1e})"
        print(f"[train] {mode}: {n_train:,} trainable params", flush=True)

    def _on_training_start(self):
        self.began = self.saved = time.time()
        if self.critic_warmup_rollouts > 0:
            self._set_critic_only(True)
        self.file = open(self.out / "progress.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["minutes", "steps", "game_hours", "frames_per_second", "attempts", "share_through_door",
                              "share_fell", "share_out_of_time", "mean_share_of_floors_reached", "mean_health_lost",
                              "true_starts", "share_through_door_from_true_start"]
                             + [f"through_door_{kind}" for kind in self.kinds])
        self.attempts_file = open(self.out / "attempts.csv", "w", newline="")
        self.attempts = csv.writer(self.attempts_file)
        self.attempts.writerow(ATTEMPT_COLUMNS)

    def _on_step(self):
        self._step_calls += 1
        if self._step_calls % 64 == 0:
            self._maybe_pause()
        for info in self.locals["infos"]:
            if "episode_summary" in info:
                self.episodes.append(info["episode_summary"])
                self.attempts.writerow([round((time.time() - self.began) / 60, 2)]
                                       + [info["episode_summary"][column] for column in ATTEMPT_COLUMNS[1:]])
        return (not self.stop_flag["requested"]) and (time.time() - self.began < self.seconds)

    def _on_rollout_end(self):
        self._maybe_pause()
        elapsed = max(1e-6, time.time() - self.began)
        frames = self.num_timesteps * self.frames_per_step
        recent, self.episodes = self.episodes, []
        row = [round(elapsed / 60, 2), self.num_timesteps, round(frames / 216000, 2), round(frames / elapsed), len(recent)]
        if recent:
            def share(some, how):
                return round(sum(e["ended"] == how for e in some) / len(some), 3) if some else ""
            true = [e for e in recent if e["began_at"] == 0]
            row += [share(recent, DOOR), share(recent, FELL), share(recent, TIME),
                    # the share of the level reached, over attempts at levels with a climb (a nose room has none, log run 117)
                    round(sum(e["reached"] / (e["floors"] - 1) for e in recent if e["floors"] > 1)
                          / max(1, sum(e["floors"] > 1 for e in recent)), 3),
                    round(sum(e["health_lost"] for e in recent) / len(recent), 2),
                    len(true), share(true, DOOR)]
            row += [share([e for e in true if e["kind"] == kind], DOOR) for kind in self.kinds]  # from the true start only
        else:
            row += [""] * (7 + len(self.kinds))
        self.writer.writerow(row)
        self.file.flush()
        self.attempts_file.flush()
        self.rollout_count += 1
        if self._critic_only and self.rollout_count > self.critic_warmup_rollouts:
            self._set_critic_only(False)
        if not self._critic_only and self.lr_end and self.lr_start and self.seconds > 0:
            frac = min(1.0, max(0.0, elapsed / self.seconds))
            cur_lr = self.lr_start + frac * (self.lr_end - self.lr_start)
            self.model.lr_schedule = lambda _, lr=cur_lr: lr
            for pg in self.model.policy.optimizer.param_groups:
                pg["lr"] = cur_lr
        if time.time() - self.saved > self.save_every_seconds:
            self.saved = time.time()
            save_model_atomic(self.model, self.out / "model")
            save_model_atomic(self.model, self.out / f"model_at_{round(elapsed / 60)}_minutes")

    def close_logs(self):
        if self.file is not None and not self.file.closed:
            self.file.flush()
            self.file.close()
        if self.attempts_file is not None and not self.attempts_file.closed:
            self.attempts_file.flush()
            self.attempts_file.close()

    def _on_training_end(self):
        self.close_logs()


def widening(start, envs):
    """Return True when the saved model has narrower observation inputs or fewer discrete actions than `envs`
    (covers v1 enemy-list widening, v2->v3->v4->v5 observation widening, and clean->clean_v2 action widening)."""
    saved = PPO.load(start, device="cpu")
    old_act = getattr(saved, "action_space", None)
    new_act = getattr(envs, "action_space", None)
    if (hasattr(old_act, "n") and hasattr(new_act, "n") and new_act.n > old_act.n):
        return True
    old_spaces = getattr(saved.observation_space, "spaces", None)
    new_spaces = getattr(envs.observation_space, "spaces", None)
    if old_spaces is None or new_spaces is None:
        return False
    if "enemies" in new_spaces and (
        "enemies" not in old_spaces or old_spaces["enemies"].shape != new_spaces["enemies"].shape
    ):
        return True
    if set(old_spaces.keys()) == set(new_spaces.keys()):
        return any(old_spaces[k].shape != new_spaces[k].shape for k in new_spaces)
    return False


def widen(model, saved):
    """Losslessly transfer weights from a narrower observation/action model into a wider one.

    Every tensor of identical shape is copied verbatim. Any input-widened Linear (dim=2, dim 1 grows)
    or Conv2d (dim=4, input channels dim 1 grows, same kernel size) keeps its existing weights and
    zero-initializes the newly added input columns/channels so the widened network reproduces the
    source policy's exact action distribution and value predictions before new training begins.
    When widening discrete actions (e.g. clean 19 -> clean_v2 20), existing action_net rows keep
    their exact weights/biases and newly added action rows initialize to weight=0, bias=-12.0 so
    existing action logits and probabilities remain lossless.
    """
    import torch
    from experiments.train_screen import enemy_list
    new, old = model.policy.state_dict(), saved.policy.state_dict()
    for name, value in old.items():
        if name not in new:
            raise ValueError(f"the saved copy has {name}, which the new network does not")
        if (name.endswith("enemies.0.weight") and value.shape[1] == enemy_list.count(1)
                and new[name].shape[1] == enemy_list.count(2)):
            new[name] = kinds_widened(value, enemy_list)
        elif new[name].shape == value.shape:
            new[name] = value.clone()
        elif value.dim() == 2 and new[name].shape[0] == value.shape[0] and new[name].shape[1] > value.shape[1]:
            grown = torch.zeros_like(new[name])
            grown[:, :value.shape[1]] = value
            new[name] = grown
        elif (value.dim() == 4 and new[name].shape[0] == value.shape[0]
              and new[name].shape[2:] == value.shape[2:] and new[name].shape[1] > value.shape[1]):
            grown = torch.zeros_like(new[name])
            grown[:, :value.shape[1], :, :] = value
            new[name] = grown
        elif name.endswith("action_net.weight") and value.dim() == 2 and new[name].shape[1] == value.shape[1] and new[name].shape[0] > value.shape[0]:
            grown = torch.zeros_like(new[name])
            grown[:value.shape[0], :] = value
            new[name] = grown
        elif name.endswith("action_net.bias") and value.dim() == 1 and new[name].shape[0] > value.shape[0]:
            grown = torch.full_like(new[name], -12.0)
            grown[:value.shape[0]] = value
            new[name] = grown
        else:
            raise ValueError(f"{name} changed shape from {tuple(value.shape)} to {tuple(new[name].shape)}")
    model.policy.load_state_dict(new)


def kinds_widened(value, enemy_list):
    """The enemy branch's first weights, from the list of version 1 to version 2 (log run 118). For each of the 12
    enemies, every number keeps its weights; the two new kind switches (106, 107) get the weights of "other",
    which is what those kinds were sent as before, so the network chooses as the copy did until training changes them."""
    import torch
    one, two = enemy_list.each(1), enemy_list.each(2)
    added = two - one
    out = torch.zeros(value.shape[0], enemy_list.count(2), dtype=value.dtype)
    for place in range(enemy_list.MOST):
        old, new = value[:, place * one:(place + 1) * one], out[:, place * two:(place + 1) * two]
        new[:, :one - 1] = old[:, :one - 1]                    # present, gaps, movement and the old kinds
        for index in range(added):
            new[:, one - 1 + index] = old[:, one - 1]          # the new kinds start as "other"
        new[:, two - 1] = old[:, one - 1]                      # "other" itself
    return out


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
    # Pure Gym invariant: refuse any run that trains on real stages.
    problems = real_stage_problems(config)
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    claim_pools(read_ledger(), config["pool"], name)   # several pools may be named, "a+b"; each must be for training
    out = new_run(HERE, name)
    print("this run is", out.name, flush=True)
    ledger = read_ledger()
    claim_pools(ledger, config["pool"], out.name)
    write_ledger(ledger)
    (out / "config.yaml").write_text(yaml.safe_dump(config))

    kinds = [kind for kind, share in config["kinds"].items() if share > 0]
    envs = SubprocVecEnv([make_env(config) for _ in range(config["workers"])], start_method="spawn")
    # Select feature extractor by architecture ("map" legacy v1 or "map_v2" compact residual + DeepSets).
    network = {}
    if config["view"]["style"] == "map":
        from experiments.train_gym.map_network import MapExtractor, MapExtractorV2
        extractor = MapExtractorV2 if config.get("arch") == "map_v2" or config["view"].get("obs_version", 1) >= 2 else MapExtractor
        network = {"policy_kwargs": {"features_extractor_class": extractor}}
    ppo_kwargs = {k: v for k, v in config["ppo"].items() if k not in ("lr_end", "bc_init", "critic_warmup_rollouts")}
    lr_start = float(ppo_kwargs["learning_rate"])
    ppo_kwargs["learning_rate"] = lr_start
    target_kl = float(ppo_kwargs.pop("target_kl", 0.0) or 0.0)
    if target_kl > 0.0:
        ppo_kwargs["target_kl"] = target_kl
    lr_end = float(config["ppo"].get("lr_end", 0.0))
    bc_init = config["ppo"].get("bc_init", "")
    critic_warmup_rollouts = int(config["ppo"].get("critic_warmup_rollouts", 0))
    save_every = float(config.get("save_every_minutes", 15)) * 60

    if config.get("from"):   # carry on from a saved copy of an earlier player, with this run's settings for learning
        start = HERE / "runs" / config["from"]
        if widening(start, envs):
            model = PPO("MultiInputPolicy", envs, seed=config["seed"], device=config["device"], verbose=0, **ppo_kwargs, **network)
            widen(model, PPO.load(start, device=config["device"]))
            print("carrying on from", start, f"(losslessly widened to obs_version={config['view'].get('obs_version', 1)})", flush=True)
        else:
            saved = PPO.load(start, device=config["device"])
            saved_clip = saved.clip_range(1.0) if callable(saved.clip_range) else saved.clip_range
            needs_rebuild = (
                saved.n_steps != ppo_kwargs["n_steps"]
                or saved.batch_size != ppo_kwargs["batch_size"]
                or saved.gamma != ppo_kwargs["gamma"]
                or saved.ent_coef != ppo_kwargs["ent_coef"]
                or saved.n_epochs != ppo_kwargs["n_epochs"]
                or abs(float(saved_clip) - float(ppo_kwargs["clip_range"])) > 1e-9
                or saved.target_kl != ppo_kwargs.get("target_kl")
            )
            if needs_rebuild:
                model = PPO("MultiInputPolicy", envs, seed=config["seed"], device=config["device"], verbose=0, **ppo_kwargs, **network)
                model.policy.load_state_dict(saved.policy.state_dict())
                print("carrying on from", start, f"(rebuilt PPO for new hyperparams: n_steps={ppo_kwargs['n_steps']}, lr={lr_start}, clip={ppo_kwargs['clip_range']}, epochs={ppo_kwargs['n_epochs']}, target_kl={ppo_kwargs.get('target_kl')})", flush=True)
            else:
                model = PPO.load(start, env=envs, device=config["device"], custom_objects={"learning_rate": lr_start})
                print("carrying on from", start, flush=True)
        model.set_random_seed(config["seed"])
    else:
        model = PPO("MultiInputPolicy", envs, seed=config["seed"], device=config["device"], verbose=0, **ppo_kwargs, **network)
        if bc_init:
            bc_path = Path(bc_init) if Path(bc_init).is_absolute() else (HERE / "runs" / bc_init)
            saved_bc = PPO.load(bc_path, device=config["device"])
            model.policy.load_state_dict(saved_bc.policy.state_dict())
            print("initialized policy weights from BC checkpoint:", bc_path, flush=True)
    stop_flag = {"requested": False}

    def _handle_stop(signum, _frame):
        if stop_flag["requested"]:
            signal.signal(signum, signal.SIG_DFL)
            raise KeyboardInterrupt
        stop_flag["requested"] = True
        sig_name = signal.Signals(signum).name
        print(f"[train] {sig_name} received; finishing current step and saving checkpoint...", flush=True)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    cb = Progress(minutes * 60, out, config["frames_per_step"], kinds, save_every_seconds=save_every,
                  lr_start=lr_start, lr_end=lr_end, critic_warmup_rollouts=critic_warmup_rollouts,
                  stop_flag=stop_flag)
    try:
        model.learn(total_timesteps=10 ** 12, callback=cb)
    except KeyboardInterrupt:
        print("[train] interrupted during update; saving latest weights...", flush=True)
    finally:
        cb.close_logs()
        save_model_atomic(model, out / "model")
        envs.close()
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
