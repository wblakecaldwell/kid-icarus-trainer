"""Fast local PPO trainer to teach Pit to clear all 14 waves in the Wave Arena gym.

Warm-starts from an existing obs_v5/clean_v2 checkpoint (e.g. 085/best_model) and trains
across all 14 waves in parallel using SubprocVecEnv + Apple MPS.

Usage (from repo/):
    venv/bin/python -m experiments.wave_arena.train_waves --start 085 --minutes 6 --name wave_v1
"""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from experiments.train_gym.map_network import MapExtractorV2
from experiments.wave_arena.env import WaveArenaEnv
from experiments.wave_arena.record_gauntlet import load_any_model
from experiments.wave_arena.waves import WAVES

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Slightly heavier sampling on multi-step / special waves (Reaper, Syren, Daphne, Tros, Eggplant Wizard).
DEFAULT_WAVE_WEIGHTS = [
    1.0,  # 1 Shemum
    1.0,  # 2 Monoeye
    1.2,  # 3 Nettler
    1.2,  # 4 McGoo
    1.2,  # 5 Komayto
    2.2,  # 6 Reaper (2 hits + 4 minions)
    1.2,  # 7 Totem
    1.1,  # 8 Zuree
    1.2,  # 9 Moila
    1.5,  # 10 Syren
    1.5,  # 11 Daphne
    1.2,  # 12 Shulm
    1.5,  # 13 Tros
    2.0,  # 14 Eggplant Wizard (jump over)
]


def _make_worker(seed: int, max_steps: int, wave_pool: list[int], wave_weights: list[float]):
    def _init():
        env = WaveArenaEnv(
            start_wave=wave_pool[0],
            single_wave=True,
            wave_pool=wave_pool,
            wave_weights=wave_weights,
            max_steps=max_steps,
            intro_frames=0,
            hit_frames=0,
            clear_frames=0,
            end_on_hit=True,
            in_room_flag=True,
        )
        env.reset(seed=seed)
        return env

    return _init


class TimedWaveCallback(BaseCallback):
    """Logs per-wave clear rates and saves intermediate + final compact checkpoints on wall-clock schedule."""

    def __init__(self, out_dir: Path, name: str, total_minutes: float, save_every_minutes: float):
        super().__init__()
        self.out_dir = out_dir
        self.name = name
        self.total_seconds = total_minutes * 60.0
        self.save_every = save_every_minutes * 60.0
        self.start_time = 0.0
        self.next_save = self.save_every
        self.next_log = 30.0
        self.attempts = np.zeros(len(WAVES) + 1, dtype=int)
        self.clears = np.zeros(len(WAVES) + 1, dtype=int)

    def _on_training_start(self) -> None:
        self.start_time = time.perf_counter()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                ev = info.get("events")
                cleared = bool(ev is not None and ev.wave_cleared)
                # Note: when single_wave clears a wave, arena.round_num already advanced by +1.
                w = int(info.get("round_num", 1))
                if cleared and w > 1:
                    w -= 1
                if 1 <= w <= len(WAVES):
                    self.attempts[w] += 1
                    if cleared:
                        self.clears[w] += 1

        elapsed = time.perf_counter() - self.start_time
        if elapsed >= self.next_log:
            tot_a = int(self.attempts.sum())
            tot_c = int(self.clears.sum())
            rate = 100.0 * tot_c / max(1, tot_a)
            per_w = " ".join(
                f"W{w}:{self.clears[w]}/{self.attempts[w]}"
                for w in range(1, len(WAVES) + 1)
                if self.attempts[w] > 0
            )
            print(f"[{elapsed/60:4.1f}m | {self.num_timesteps:7d} steps] clears={tot_c}/{tot_a} ({rate:4.1f}%) | {per_w}", flush=True)
            self.attempts[:] = 0
            self.clears[:] = 0
            self.next_log += 30.0

        if elapsed >= self.next_save:
            mins = int(round(elapsed / 60.0))
            ckpt = self.out_dir / f"{self.name}_{mins}m.zip"
            self.model.save(ckpt, exclude=["policy.optimizer"])
            print(f"  saved checkpoint: {ckpt}", flush=True)
            self.next_save += self.save_every

        return elapsed < self.total_seconds


def train(
    *,
    start_ref: str = "085",
    start_copy: str = "best_model",
    name: str = "wave_v1",
    minutes: float = 6.0,
    save_every: float = 3.0,
    workers: int = 12,
    device: str = "mps",
    lr: float = 1.5e-4,
    ent_coef: float = 0.012,
    max_steps: int = 360,
    seed: int = 100,
) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    wave_pool = list(range(1, len(WAVES) + 1))
    wave_weights = DEFAULT_WAVE_WEIGHTS

    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    envs = SubprocVecEnv(
        [_make_worker(seed + i * 17, max_steps, wave_pool, wave_weights) for i in range(workers)],
        start_method="spawn",
    )
    try:
        policy_kwargs = dict(features_extractor_class=MapExtractorV2)
        model = PPO(
            "MultiInputPolicy",
            envs,
            learning_rate=lr,
            n_steps=256,
            batch_size=512,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.18,
            ent_coef=ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=device,
            verbose=0,
        )
        if start_ref:
            base, run_name = load_any_model(start_ref, start_copy)
            model.policy.load_state_dict(base.policy.state_dict(), strict=True)
            print(f"Warm-started {name} from {run_name} on {device} ({workers} workers)", flush=True)

        cb = TimedWaveCallback(MODELS_DIR, name, total_minutes=minutes, save_every_minutes=save_every)
        model.learn(total_timesteps=50_000_000, callback=cb, progress_bar=False)

        final_path = MODELS_DIR / f"{name}.zip"
        model.save(final_path, exclude=["policy.optimizer"])
        print(f"Saved final Wave Arena specialist: {final_path}", flush=True)
        return final_path
    finally:
        envs.close()


def main():
    parser = argparse.ArgumentParser(description="Train a PPO specialist in the 14-wave Wave Arena gym.")
    parser.add_argument("--start", type=str, default="085", help="Run ref to warm-start from (empty for scratch)")
    parser.add_argument("--copy", type=str, default="best_model", help="Checkpoint name inside start run")
    parser.add_argument("--name", type=str, default="wave_v1", help="Output model name in wave_arena/models/")
    parser.add_argument("--minutes", type=float, default=6.0, help="Wall-clock training duration in minutes")
    parser.add_argument("--save-every", type=float, default=3.0, help="Checkpoint cadence in minutes")
    parser.add_argument("--workers", type=int, default=12, help="Parallel SubprocVecEnv workers")
    parser.add_argument("--device", type=str, default="mps", help="Torch device (mps or cpu)")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate")
    parser.add_argument("--ent-coef", type=float, default=0.012, help="Entropy bonus")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    args = parser.parse_args()
    train(
        start_ref=args.start,
        start_copy=args.copy,
        name=args.name,
        minutes=args.minutes,
        save_every=args.save_every,
        workers=args.workers,
        device=args.device,
        lr=args.lr,
        ent_coef=args.ent_coef,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
