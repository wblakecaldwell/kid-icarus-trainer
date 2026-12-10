"""Unified benchmark, automated failure diagnostics, and ledger writer.

Evaluates any saved run/checkpoint across:
  1. Held-out gym (test-1) without enemies
  2. Held-out gym (test-1) with enemies
  3. Made-up nose rooms at random health (1..7)
  4. Real Stage 1 (blind zero-shot): standard + D-007 noisy (random start wait + 5% bumps)
  5. Real Stage 2 (blind zero-shot): standard + D-007 noisy

Outputs a clean summary + automated failure diagnostics (death-height histogram,
side-room deaths, top killers, stall zones) and appends a structured record to
experiments/ledger.jsonl.

Usage (from repo/):
    venv/bin/python -m experiments.bench RUN [copy=model] [seed=100]
        [stage_attempts=50] [noisy_attempts=50] [gym_each=50] [nose_attempts=50]
        [workers=12] [hypothesis="..."] [finding="..."] [--quick] [--no-ledger]
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np
import yaml

from experiments.runs import find_run

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "experiments" / "ledger.jsonl"
DEFAULT_SEED = 100
DEFAULT_WORKERS = min(12, max(1, (os.cpu_count() or 4) - 2))

# D-007 anti-memorization noise defaults
NOISY_MAX_WAIT_FRAMES = 30
NOISY_BUMP_PROB = 0.05


def git_short_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def machine_tag():
    return f"mac-{platform.machine()}"


def archive_weights_only(src_zip, dst_zip):
    """Copy a Stable-Baselines3 .zip checkpoint without Adam optimizer state (~3x smaller)."""
    src_zip, dst_zip = Path(src_zip), Path(dst_zip)
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "pytorch_variables.pth" or "optimizer" in item.filename:
                continue
            zout.writestr(item, zin.read(item.filename))
    return dst_zip


def _nearest_enemy_kind(emulator):
    """Return the kind ID of the enemy closest to Pit, or None."""
    from experiments.train_screen import enemy_list
    found = enemy_list.enemies(enemy_list.ram(emulator))
    enemies_only = [(kind, across, down) for kind, across, down in found.values() if kind != enemy_list.HEART]
    if not enemies_only:
        return None
    nearest = min(enemies_only, key=lambda item: max(abs(item[1]), abs(item[2])))
    return int(nearest[0])


def _eval_stage_chunk(args):
    """Run a chunk of real-stage attempts in one worker process with failure diagnostics."""
    import torch
    from stable_baselines3 import PPO
    from experiments.play_real import stage_env

    torch.set_num_threads(1)
    run_dir, model_path, stage, attempt_seeds, noisy = args
    saved = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
    cfg = dict(saved, judge_stage=stage)
    env, _ = stage_env(cfg)
    model = PPO.load(model_path, device="cpu")

    records = []
    try:
        for attempt_seed in attempt_seeds:
            rng = np.random.default_rng(attempt_seed)
            model.set_random_seed(int(attempt_seed))
            obs, _ = env.reset(seed=int(attempt_seed))
            if noisy:
                wait = int(rng.integers(0, NOISY_MAX_WAIT_FRAMES + 1))
                if wait > 0:
                    env.emulator.step((), wait)
                    env.reading = env.reading if hasattr(env, "reading") else None
                    from src import state as states
                    env.reading = states.read(env.emulator)
                    obs = env._observe()

            last_action = None
            entered_side_room = False
            died_in_side_room = False
            last_enemy_kind = None
            ended_summary = None

            while True:
                action, _ = model.predict(obs, deterministic=False)
                if noisy and rng.random() < NOISY_BUMP_PROB:
                    if last_action is not None and rng.random() < 0.5:
                        action = last_action
                    else:
                        action = env.action_space.sample()
                last_action = action

                in_side_before = env.away_from is not None
                if in_side_before:
                    entered_side_room = True
                if not in_side_before:
                    ek = _nearest_enemy_kind(env.emulator)
                    if ek is not None:
                        last_enemy_kind = ek

                obs, _, done, stopped, info = env.step(action)
                if env.away_from is not None:
                    entered_side_room = True

                if done or stopped:
                    ended_summary = info["episode_summary"]
                    died_in_side_room = bool(ended_summary["died"] and (in_side_before or env.away_from is not None))
                    break

            climbed = int(ended_summary["player_climbed"])
            ended_at = int(ended_summary["ended_at"])
            if ended_summary["cleared"]:
                outcome = "cleared"
                killer = "none"
            elif ended_summary["stalled"]:
                outcome = "stalled"
                killer = "stall"
            elif died_in_side_room:
                outcome = "died_side_room"
                killer = "side_room"
            elif ended_summary["fell"]:
                outcome = "died_fall"
                killer = "fall"
            else:
                outcome = "died_enemy"
                killer = f"enemy_{last_enemy_kind}" if last_enemy_kind is not None else "enemy_unknown"

            records.append({
                "seed": int(attempt_seed),
                "climbed": climbed,
                "ended_at": ended_at,
                "outcome": outcome,
                "killer": killer,
                "entered_side_room": entered_side_room,
                "died_in_side_room": died_in_side_room,
                "hits": int(ended_summary.get("hits", 0)),
                "steps": int(ended_summary.get("steps", 0)),
            })
    finally:
        env.close()
    return records


def _summarize_stage(records):
    heights = sorted(r["climbed"] for r in records)
    n = len(records)
    outcomes = Counter(r["outcome"] for r in records)
    killers = Counter(r["killer"] for r in records if r["outcome"].startswith("died"))
    death_bins = Counter()
    stall_bins = Counter()
    for r in records:
        lo = max(0, (r["ended_at"] // 200) * 200)
        label = f"{lo}-{lo + 199}"
        if r["outcome"].startswith("died"):
            death_bins[label] += 1
        elif r["outcome"] == "stalled":
            stall_bins[label] += 1
    p90_idx = min(n - 1, int(0.9 * n))
    return {
        "attempts": n,
        "clears": outcomes["cleared"],
        "clear_rate": round(outcomes["cleared"] / max(1, n), 4),
        "median_px": int(statistics.median(heights)) if heights else 0,
        "mean_px": round(sum(heights) / max(1, n), 1),
        "p90_px": int(heights[p90_idx]) if heights else 0,
        "max_px": int(heights[-1]) if heights else 0,
        "endings": dict(outcomes),
        "entered_side_room": sum(r["entered_side_room"] for r in records),
        "died_in_side_room": sum(r["died_in_side_room"] for r in records),
        "top_death_bins": dict(death_bins.most_common(5)),
        "top_killers": dict(killers.most_common(5)),
        "top_stall_bins": dict(stall_bins.most_common(3)),
    }


def _eval_gym_kind(args):
    """Run one gym level kind in one worker process."""
    import torch
    from stable_baselines3 import PPO
    from experiments.train_gym.env import GymEnv

    torch.set_num_threads(1)
    run_dir, model_path, pool, kind, each, seed, enemies = args
    saved = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
    config = dict(
        saved,
        pool=pool,
        kinds={kind: 1},
        starts=dict(saved["starts"], true_start_share=1.0),
        reward=dict(saved["reward"], end_at_first_hit=False),
        real_stage={"share": 0.0},
        nose_room={"share": 0.0},
        battle={"share": 0.0},
        enemies={"share": 0.0, "lowest_health": saved["reward"]["full_health"], "heavy_share": 0.0},
        decoy_doors={"share": 0.0},
        pickups={"share": 0.0},
    )
    env = GymEnv(config)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(seed)
    cleared = 0
    total = 0
    health_lost = 0
    kills = 0
    try:
        for line in env.pool[kind][:each]:
            obs, _ = env.reset(seed=seed, options={"kind": kind, "seed": line["seed"], "start": 0, "enemies": enemies})
            while True:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, ended, cut_off, info = env.step(action)
                if ended or cut_off:
                    s = info["episode_summary"]
                    total += 1
                    cleared += int(s["ended"] == "door")
                    health_lost += int(s["health_lost"])
                    kills += int(s.get("kills", 0))
                    break
    finally:
        env.close()
    return kind, cleared, total, health_lost, kills


def _eval_nose_chunk(args):
    """Run a chunk of made-up nose room attempts at random health (1..7)."""
    import torch
    from stable_baselines3 import PPO
    from experiments.train_gym.env import GymEnv

    torch.set_num_threads(1)
    run_dir, model_path, room_seeds = args
    saved = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
    today = yaml.safe_load((REPO / "experiments" / "train_gym" / "config.yaml").read_text())
    nose_cfg = dict(today["nose_room"], share=1.0, lowest_health=1)
    config = dict(
        saved,
        pool="test-1",
        kinds={"flat": 1},
        nose_room=nose_cfg,
        real_stage={"share": 0.0},
        battle={"share": 0.0},
        starts=dict(saved["starts"], true_start_share=1.0),
        reward=dict(saved["reward"], end_at_first_hit=False),
    )
    env = GymEnv(config)
    model = PPO.load(model_path, device="cpu")
    cleared = 0
    all_killed = 0
    kills = 0
    health_lost = 0
    seconds = 0.0
    try:
        for rseed in room_seeds:
            model.set_random_seed(int(rseed))
            obs, _ = env.reset(seed=int(rseed), options={"nose_room": True})
            while True:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, ended, cut_off, info = env.step(action)
                if ended or cut_off:
                    s = info["episode_summary"]
                    cleared += int(s["ended"] == "cleared")
                    all_killed += int(s["kills"] >= 8)
                    kills += int(s["kills"])
                    health_lost += int(s["health_lost"])
                    seconds += s["steps"] * config["frames_per_step"] / 60.0
                    break
    finally:
        env.close()
    return cleared, all_killed, kills, health_lost, seconds, len(room_seeds)


def _split_chunks(items, n_chunks):
    n_chunks = max(1, min(n_chunks, len(items)))
    return [items[i::n_chunks] for i in range(n_chunks)]


def benchmark(run_ref, copy="model", seed=DEFAULT_SEED, stage_attempts=50, noisy_attempts=50,
              gym_each=50, nose_attempts=50, workers=DEFAULT_WORKERS):
    run_dir = find_run(str(run_ref))
    model_path = run_dir / f"{copy}.zip"
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())

    from experiments.train_gym.measure import KINDS
    from experiments.train_gym.pool import kinds_in

    t0 = time.time()
    pool = "test-1"
    pool_kinds = [k for k in KINDS if k in kinds_in(pool)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        # 1 & 2. Held-out gym (without & with enemies)
        gym_no_futs = [ex.submit(_eval_gym_kind, (str(run_dir), str(model_path), pool, k, gym_each, seed, False)) for k in pool_kinds]
        gym_en_futs = [ex.submit(_eval_gym_kind, (str(run_dir), str(model_path), pool, k, gym_each, seed, True)) for k in pool_kinds]

        # 3. Nose rooms (random health 1..7)
        nose_seeds = [1_000_000 + i for i in range(nose_attempts)]
        nose_futs = [ex.submit(_eval_nose_chunk, (str(run_dir), str(model_path), ch)) for ch in _split_chunks(nose_seeds, min(workers, 8))]

        # 4 & 5. Real Stage 1 & Stage 2 (standard + D-007 noisy)
        s1_seeds = [seed + i for i in range(stage_attempts)]
        s1_noisy_seeds = [seed + 10_000 + i for i in range(noisy_attempts)]
        s2_seeds = [seed + 20_000 + i for i in range(stage_attempts)]
        s2_noisy_seeds = [seed + 30_000 + i for i in range(noisy_attempts)]

        s1_futs = [ex.submit(_eval_stage_chunk, (str(run_dir), str(model_path), 1, ch, False)) for ch in _split_chunks(s1_seeds, workers)]
        s1n_futs = [ex.submit(_eval_stage_chunk, (str(run_dir), str(model_path), 1, ch, True)) for ch in _split_chunks(s1_noisy_seeds, workers)]
        s2_futs = [ex.submit(_eval_stage_chunk, (str(run_dir), str(model_path), 2, ch, False)) for ch in _split_chunks(s2_seeds, workers)]
        s2n_futs = [ex.submit(_eval_stage_chunk, (str(run_dir), str(model_path), 2, ch, True)) for ch in _split_chunks(s2_noisy_seeds, workers)]

        def collect_gym(futs):
            by_kind = {}
            tot_c = tot_n = tot_hl = tot_k = 0
            for f in futs:
                k, c, n, hl, kl = f.result()
                by_kind[k] = f"{c}/{n}"
                tot_c += c
                tot_n += n
                tot_hl += hl
                tot_k += kl
            return {
                "cleared": tot_c,
                "total": tot_n,
                "rate": round(tot_c / max(1, tot_n), 4),
                "mean_health_lost": round(tot_hl / max(1, tot_n), 2),
                "mean_kills": round(tot_k / max(1, tot_n), 2),
                "by_kind": by_kind,
            }

        gym_no = collect_gym(gym_no_futs)
        gym_en = collect_gym(gym_en_futs)

        nc = nak = nk = nhl = ntot = 0
        nsec = 0.0
        for f in nose_futs:
            c, ak, kl, hl, sec, cnt = f.result()
            nc += c
            nak += ak
            nk += kl
            nhl += hl
            nsec += sec
            ntot += cnt
        nose = {
            "cleared": nc,
            "all_killed": nak,
            "total": ntot,
            "rate": round(nc / max(1, ntot), 4),
            "mean_kills": round(nk / max(1, ntot), 2),
            "health_lost_per_min": round(nhl / max(1e-6, nsec / 60.0), 2),
        }

        s1_recs = [r for f in s1_futs for r in f.result()]
        s1n_recs = [r for f in s1n_futs for r in f.result()]
        s2_recs = [r for f in s2_futs for r in f.result()]
        s2n_recs = [r for f in s2n_futs for r in f.result()]

    elapsed = round(time.time() - t0, 1)
    metrics = {
        "gym_no_enemies": gym_no,
        "gym_enemies": gym_en,
        "nose_room_random_hp": nose,
        "stage1": _summarize_stage(s1_recs),
        "stage1_noisy": _summarize_stage(s1n_recs),
        "stage2": _summarize_stage(s2_recs),
        "stage2_noisy": _summarize_stage(s2n_recs),
        "eval_seconds": elapsed,
    }
    return run_dir, saved, metrics


def print_report(run_name, copy, metrics):
    g0, ge, nr = metrics["gym_no_enemies"], metrics["gym_enemies"], metrics["nose_room_random_hp"]
    print(f"\n=== BENCHMARK: {run_name} / {copy} ({metrics['eval_seconds']}s) ===")
    print(f"  Gym test-1 (no enemies): {g0['cleared']}/{g0['total']} ({g0['rate']*100:.1f}%)")
    print(f"  Gym test-1 (enemies):    {ge['cleared']}/{ge['total']} ({ge['rate']*100:.1f}%)  hp_lost={ge['mean_health_lost']}  kills={ge['mean_kills']}")
    print(f"  Nose room (rand hp 1-7): {nr['cleared']}/{nr['total']} ({nr['rate']*100:.1f}%)  all8={nr['all_killed']}  mean_kills={nr['mean_kills']}")
    for label, key in [("Stage 1 (blind)", "stage1"), ("Stage 1 (D-007 noisy)", "stage1_noisy"),
                       ("Stage 2 (blind)", "stage2"), ("Stage 2 (D-007 noisy)", "stage2_noisy")]:
        s = metrics[key]
        print(f"  {label:22s}: clears={s['clears']}/{s['attempts']} ({s['clear_rate']*100:.1f}%)  "
              f"median={s['median_px']}px  p90={s['p90_px']}px  max={s['max_px']}px  "
              f"side_room_deaths={s['died_in_side_room']}/{s['entered_side_room']}")
        if s["top_death_bins"]:
            print(f"      death bins: {s['top_death_bins']}  killers: {s['top_killers']}")
        if s["top_stall_bins"]:
            print(f"      stall bins: {s['top_stall_bins']}")


def read_train_stats(run_dir, copy="model"):
    """Read (train_minutes, train_steps, game_hours) from progress.csv for a run/copy."""
    import csv
    import re
    progress = Path(run_dir) / "progress.csv"
    if not progress.exists():
        return {"train_minutes": 0.0, "train_steps": 0, "game_hours": 0.0}
    target_min = None
    m = re.match(r"^model_at_(\d+)_minutes$", str(copy))
    if m:
        target_min = float(m.group(1))
    chosen = None
    with open(progress, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                mins = float(row["minutes"])
            except (KeyError, ValueError, TypeError):
                continue
            chosen = row
            if target_min is not None and mins >= target_min:
                break
    if not chosen:
        return {"train_minutes": 0.0, "train_steps": 0, "game_hours": 0.0}
    return {
        "train_minutes": round(float(chosen.get("minutes", 0.0)), 2),
        "train_steps": int(float(chosen.get("steps", 0))),
        "game_hours": round(float(chosen.get("game_hours", 0.0)), 2),
    }


def append_ledger(run_dir, copy, saved, metrics, seed, hypothesis, finding):
    stats = read_train_stats(run_dir, copy)
    row = {
        "run_id": run_dir.name,
        "copy": copy,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_short_head(),
        "machine": machine_tag(),
        "seed": seed,
        "parent": saved.get("from", ""),
        "obs_version": saved.get("view", {}).get("obs_version", 1),
        "arch": saved.get("arch", saved.get("view", {}).get("style", "map")),
        "real_stage_share": saved.get("real_stage", {}).get("share", 0.0),
        "train_minutes": stats["train_minutes"],
        "train_steps": stats["train_steps"],
        "game_hours": stats["game_hours"],
        "hypothesis": hypothesis,
        "finding": finding,
        "metrics": metrics,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def main():
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    kv = dict(a.split("=", 1) for a in args if "=" in a and not a.startswith("--"))
    pos = [a for a in args if "=" not in a and not a.startswith("--")]
    if not pos:
        raise SystemExit(__doc__)

    run_ref = pos[0]
    copy = kv.get("copy", "model")
    seed = int(kv.get("seed", DEFAULT_SEED))
    workers = int(kv.get("workers", DEFAULT_WORKERS))
    if "--quick" in flags:
        stage_attempts = int(kv.get("stage_attempts", 20))
        noisy_attempts = int(kv.get("noisy_attempts", 20))
        gym_each = int(kv.get("gym_each", 15))
        nose_attempts = int(kv.get("nose_attempts", 20))
    else:
        stage_attempts = int(kv.get("stage_attempts", 50))
        noisy_attempts = int(kv.get("noisy_attempts", 50))
        gym_each = int(kv.get("gym_each", 50))
        nose_attempts = int(kv.get("nose_attempts", 50))

    run_dir, saved, metrics = benchmark(
        run_ref, copy=copy, seed=seed, stage_attempts=stage_attempts,
        noisy_attempts=noisy_attempts, gym_each=gym_each,
        nose_attempts=nose_attempts, workers=workers,
    )
    print_report(run_dir.name, copy, metrics)

    out_json = run_dir / f"bench-{copy}-seed{seed}.json"
    out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {out_json}")

    if "--no-ledger" not in flags:
        hypothesis = kv.get("hypothesis", "").strip()
        finding = kv.get("finding", "").strip()
        if not hypothesis or not finding:
            print("  NOTE: skipped ledger append (pass hypothesis='...' and finding='...' to record in ledger.jsonl)")
        else:
            append_ledger(run_dir, copy, saved, metrics, seed, hypothesis, finding)
            print(f"  appended to {LEDGER}")


if __name__ == "__main__":
    main()
