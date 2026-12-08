"""Behavior Cloning (BC) warm-start from the gym's own proven damage-free routes.

Collects (obs_v2, clean_action) transitions by replaying verified gym proof trajectories
across training pools (0% real stages), trains MapExtractorV2's PPO policy actor via
cross-entropy on Apple MPS, and saves a standard SB3 PPO .zip checkpoint that can be
benchmarked directly or used as `ppo.bc_init=...` for Pure-Gym PPO fine-tuning.

Usage (from repo/):
    venv/bin/python -m experiments.train_gym.bc_pretrain RUN_NAME pool=POOL
        [each=120] [epochs=10] [lr=0.001] [batch_size=512] [workers=12] [seed=0]
"""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import yaml
from stable_baselines3 import PPO

from experiments.runs import new_run
from experiments.train_gym.env import GymEnv, LEAD_IN, frames_of
from experiments.train_gym.map_network import MapExtractorV2
from experiments.train_gym.pool import claim_pools, read_ledger, write_ledger
from experiments.train_screen.env import CLEAN_ACTIONS

HERE = Path(__file__).parent
CLEAN_LOOKUP = {tuple(sorted(a)): idx for idx, a in enumerate(CLEAN_ACTIONS)}


def buttons_to_clean_index(buttons):
    """Map an arbitrary NES button tuple from a gym proof onto CLEAN_ACTIONS (0..18)."""
    b = set(buttons)
    side = ("LEFT",) if "LEFT" in b and "RIGHT" not in b else (("RIGHT",) if "RIGHT" in b and "LEFT" not in b else ())
    shoot = ("B",) if "B" in b else ()
    # Holding DOWN suppresses jump in Kid Icarus; prioritize DOWN only when A/B are absent.
    if "DOWN" in b and "A" not in b and "B" not in b:
        return CLEAN_LOOKUP[("DOWN",)]
    jump = ("A",) if "A" in b else ()
    aim_up = ("UP",) if ("UP" in b and "B" in b) else ()
    key = tuple(sorted(side + aim_up + jump + shoot))
    return CLEAN_LOOKUP.get(key, 0)


def _collect_kind(args):
    """Replay up to `each` proven levels of one kind and collect (map, numbers, entities, action)."""
    config, kind, each, seed = args
    cfg = dict(
        config,
        kinds={kind: 1},
        enemies={"share": 0.0},
        nose_room={"share": 0.0},
        battle={"share": 0.0},
        real_stage={"share": 0.0},
        sticky_action_prob=0.0,
        starts=dict(config["starts"], true_start_share=1.0),
    )
    env = GymEnv(cfg)
    every = config["frames_per_step"]
    maps, nums, ents, acts = [], [], [], []
    levels_ok = 0
    try:
        for line in env.pool[kind][:each]:
            pressed = frames_of(line)
            obs, _ = env.reset(seed=seed, options={"kind": kind, "seed": line["seed"], "start": 0, "enemies": False})
            frame = LEAD_IN
            while frame < len(pressed):
                # Majority/representative button combo over the 4-frame decision window
                chunk = pressed[frame:frame + every]
                act_idx = buttons_to_clean_index(chunk[0])
                maps.append(obs["map"])
                nums.append(obs["numbers"])
                ents.append(obs["entities"])
                acts.append(act_idx)
                obs, _, ended, cut_off, _ = env.step(act_idx)
                frame += every
                if ended or cut_off:
                    break
            levels_ok += 1
    finally:
        env.close()
    if not acts:
        return kind, 0, None, None, None, None
    return (
        kind,
        levels_ok,
        np.asarray(maps, dtype=np.float32),
        np.asarray(nums, dtype=np.float32),
        np.asarray(ents, dtype=np.float32),
        np.asarray(acts, dtype=np.int64),
    )


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    name = args[0]
    kv = dict(a.split("=", 1) for a in args[1:] if "=" in a)

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["pool"] = kv.get("pool", "nine-hours+caves-1+low-caves-1+chutes-1+up-throughs-1")
    config["buttons"] = "clean"
    config["arch"] = "map_v2"
    config["view"] = {"style": "map", "obs_version": 2, "start_door": "solid", "enemies": False, "enemy_kinds": 2}
    config["real_stage"]["share"] = 0.0
    config["seed"] = int(kv.get("seed", 0))
    for k in ("cave", "low-cave", "chute", "up-through"):
        config["kinds"][k] = 1
    kinds = [k for k, v in config["kinds"].items() if v > 0]

    each = int(kv.get("each", 120))
    epochs = int(kv.get("epochs", 10))
    lr = float(kv.get("lr", 1e-3))
    batch_size = int(kv.get("batch_size", 512))
    workers = int(kv.get("workers", min(12, max(1, (os.cpu_count() or 4) - 2))))

    claim_pools(read_ledger(), config["pool"], name)
    out = new_run(HERE, name)
    ledger = read_ledger()
    claim_pools(ledger, config["pool"], out.name)
    write_ledger(ledger)
    (out / "config.yaml").write_text(yaml.safe_dump(config))
    print(f"BC pretrain run: {out.name} ({len(kinds)} kinds x up to {each} proven levels)", flush=True)

    t0 = time.time()
    all_maps, all_nums, all_ents, all_acts = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_collect_kind, (config, k, each, config["seed"])) for k in kinds]
        for f in futs:
            kind, n_lv, m, nu, en, ac = f.result()
            if ac is not None:
                all_maps.append(m)
                all_nums.append(nu)
                all_ents.append(en)
                all_acts.append(ac)
                print(f"  collected {kind:15s}: {n_lv:3d} levels, {len(ac):6d} steps", flush=True)

    X_map = np.concatenate(all_maps, axis=0)
    X_num = np.concatenate(all_nums, axis=0)
    X_ent = np.concatenate(all_ents, axis=0)
    Y = np.concatenate(all_acts, axis=0)
    N = len(Y)
    print(f"Total dataset: {N:,} transitions collected in {time.time() - t0:.1f}s", flush=True)

    # Create a single dummy GymEnv to instantiate the exact SB3 PPO policy with MapExtractorV2
    dummy_env = GymEnv(dict(config, kinds={kinds[0]: 1}))
    device = config["device"]
    ppo_kwargs = {k: v for k, v in config["ppo"].items() if k not in ("lr_end", "bc_init", "critic_warmup_rollouts")}
    model = PPO(
        "MultiInputPolicy",
        dummy_env,
        seed=config["seed"],
        device=device,
        verbose=0,
        policy_kwargs={"features_extractor_class": MapExtractorV2},
        **ppo_kwargs,
    )
    dummy_env.close()

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"MapExtractorV2 PPO policy parameters: {n_params:,} (device={device})", flush=True)

    # Train/val split (95/5)
    rng = np.random.default_rng(config["seed"])
    perm = rng.permutation(N)
    split = int(0.95 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    optimizer = torch.optim.AdamW(model.policy.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    t1 = time.time()
    for ep in range(1, epochs + 1):
        model.policy.train()
        rng.shuffle(tr_idx)
        tr_loss = tr_correct = 0
        for start in range(0, len(tr_idx), batch_size):
            idx = tr_idx[start:start + batch_size]
            obs_t = {
                "map": torch.from_numpy(X_map[idx]).to(device),
                "numbers": torch.from_numpy(X_num[idx]).to(device),
                "entities": torch.from_numpy(X_ent[idx]).to(device),
            }
            y_t = torch.from_numpy(Y[idx]).to(device)
            dist = model.policy.get_distribution(obs_t)
            logits = dist.distribution.logits
            loss = loss_fn(logits, y_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(idx)
            tr_correct += int((logits.argmax(dim=1) == y_t).sum().item())
        scheduler.step()

        model.policy.eval()
        va_loss = va_correct = 0
        with torch.no_grad():
            for start in range(0, len(va_idx), batch_size):
                idx = va_idx[start:start + batch_size]
                obs_t = {
                    "map": torch.from_numpy(X_map[idx]).to(device),
                    "numbers": torch.from_numpy(X_num[idx]).to(device),
                    "entities": torch.from_numpy(X_ent[idx]).to(device),
                }
                y_t = torch.from_numpy(Y[idx]).to(device)
                logits = model.policy.get_distribution(obs_t).distribution.logits
                va_loss += float(loss_fn(logits, y_t).item()) * len(idx)
                va_correct += int((logits.argmax(dim=1) == y_t).sum().item())

        print(
            f"  epoch {ep:2d}/{epochs}: train_loss={tr_loss/len(tr_idx):.4f} acc={100*tr_correct/len(tr_idx):.1f}% | "
            f"val_loss={va_loss/len(va_idx):.4f} acc={100*va_correct/len(va_idx):.1f}%",
            flush=True,
        )

    model.save(out / "model")
    print(f"Saved BC checkpoint to {out / 'model.zip'} ({time.time() - t1:.1f}s training)", flush=True)


if __name__ == "__main__":
    main()
