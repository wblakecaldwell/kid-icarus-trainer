"""Measures gym players in battles on levels kept for testing (log run 116), the same way every time.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.battle_measure RUN [each=25] [copies=all] [only=MINUTES,...] [seed=100]
    venv/bin/python -m experiments.train_gym.battle_measure RUN room=on [each=50] [copies=all] [only=...] [health=random]

With room=on it measures the made-up nose room instead (log run 117): EACH attempts, the room's ledges drawn
with seeds 1,000,000 and up (training draws its rooms from the run's own random numbers, so the same room may
come up in both, by chance), each from the moment Pit is in the room. It prints rooms cleared (out through the
door once all eight noses are dead), rooms with all eight killed, kills a room, seconds alive and health lost a
minute; and writes nose-room-test.csv.

A battle is a walled test level from its start with enemies always enabled from
the busiest first-world settings, a fixed time (battle.seconds in today's config.yaml, 45). Each copy plays one
battle on each of the first EACH levels of each walled test kind, with its buttons sampled from its preferences
and the random choices seeded the same for every copy, so the same copy always gets the same numbers.

Prints, for each copy: battles survived to the end of the time, the middle seconds alive, kills per minute and
health lost per minute of play. Writes every battle to battle-test.csv in the run's folder. An experiment
measurement, not the evaluation harness: it sets no floor, and nothing here is a result.
"""

import csv
import multiprocessing
import statistics
import sys
from pathlib import Path

import yaml

from experiments.train_gym.measure import minutes_of

HERE = Path(__file__).resolve().parent
POOL = "test-caves-1+test-low-caves-1+test-chutes-1+test-up-throughs-1"
SEED = 100
COLUMNS = ["copy", "minutes", "kind", "seed", "ended", "seconds", "health_lost", "kills"]


def play(task):
    """One copy, one battle on each level, in its own process. Gives one row per battle."""
    import torch
    from stable_baselines3 import PPO

    from experiments.train_gym.env import GymEnv
    from experiments.train_gym.pool import kinds_in
    torch.set_num_threads(1)
    run, model_path, each, seed = task
    saved = yaml.safe_load((Path(run) / "config.yaml").read_text())
    today = yaml.safe_load((HERE / "config.yaml").read_text())
    kinds = kinds_in(POOL)
    battle = dict(today["battle"], kinds=kinds)
    reward = dict(saved["reward"], **{key: today["reward"][key] for key in ("per_kill", "kills_paid_per_floor")})
    config = dict(saved, pool=POOL, kinds={kind: 1 for kind in kinds}, battle=battle, reward=reward,
                  enemies={"share": 1.0}, starts=dict(saved["starts"], true_start_share=1.0))
    env = GymEnv(config)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(seed)
    minutes = minutes_of(Path(model_path))
    rows = []
    for kind in kinds:
        for line in env.pool[kind][:each]:
            observation, _ = env.reset(seed=seed, options={"kind": kind, "seed": line["seed"], "start": 0, "battle": True})
            while True:
                action, _ = model.predict(observation, deterministic=False)
                observation, _, ended, cut_off, info = env.step(action)
                if ended or cut_off:
                    summary = info["episode_summary"]
                    rows.append([Path(model_path).stem, minutes if minutes is not None else "end", kind, line["seed"],
                                 summary["ended"], round(summary["steps"] * config["frames_per_step"] / 60, 1),
                                 summary["health_lost"], summary["kills"]])
                    break
    env.close()
    return rows


def play_room(task):
    """One copy, EACH attempts in made-up nose rooms, in its own process."""
    import torch
    from stable_baselines3 import PPO

    from experiments.train_gym.env import GymEnv
    torch.set_num_threads(1)
    run, model_path, each, seed, lowest = task
    saved = yaml.safe_load((Path(run) / "config.yaml").read_text())
    today = yaml.safe_load((HERE / "config.yaml").read_text())
    config = dict(saved, nose_room=dict(today["nose_room"], lowest_health=lowest), reward=dict(saved["reward"], **{key: today["reward"][key] for key in ("per_kill", "kills_paid_per_floor")}))
    env = GymEnv(config)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(seed)
    minutes = minutes_of(Path(model_path))
    rows = []
    for number in range(each):
        observation, _ = env.reset(seed=1_000_000 + number, options={"nose_room": True})
        while True:
            action, _ = model.predict(observation, deterministic=False)
            observation, _, ended, cut_off, info = env.step(action)
            if ended or cut_off:
                summary = info["episode_summary"]
                rows.append([Path(model_path).stem, minutes if minutes is not None else "end", "nose-room", 1_000_000 + number,
                             summary["ended"], round(summary["steps"] * config["frames_per_step"] / 60, 1),
                             summary["health_lost"], summary["kills"]])
                break
    env.close()
    return rows


def room_table(rows):
    copies = sorted({row[0] for row in rows}, key=lambda name: (minutes_of(Path(name)) is None, minutes_of(Path(name)) or 0))
    print("\nmade-up nose rooms, one attempt each (cleared: out through the door once all eight noses were dead)")
    print(f"{'copy':>26}  {'rooms':>5}  {'cleared':>7}  {'all 8 killed':>12}  {'kills a room':>12}  {'middle seconds':>14}  {'health lost/min':>15}  ended")
    for copy in copies:
        mine = [row for row in rows if row[0] == copy]
        seconds = sum(row[5] for row in mine)
        endings = {how: sum(row[4] == how for row in mine) for how in sorted({row[4] for row in mine})}
        print(f"{copy:>26}  {len(mine):>5}  {endings.get('cleared', 0):>7}  {sum(row[7] >= 8 for row in mine):>12}  "
              f"{sum(row[7] for row in mine) / len(mine):>12.2f}  {statistics.median(row[5] for row in mine):>14.1f}  "
              f"{sum(row[6] for row in mine) / seconds * 60:>15.2f}  {endings}")


def table(rows):
    copies = sorted({row[0] for row in rows}, key=lambda name: (minutes_of(Path(name)) is None, minutes_of(Path(name)) or 0))
    print(f"\nbattles on '{POOL}', one from each level's start (survived: alive at the end of the time)")
    print(f"{'copy':>26}  {'battles':>7}  {'survived':>8}  {'middle seconds':>14}  {'kills/min':>9}  {'health lost/min':>15}  ended")
    for copy in copies:
        mine = [row for row in rows if row[0] == copy]
        seconds = sum(row[5] for row in mine)
        endings = {how: sum(row[4] == how for row in mine) for how in sorted({row[4] for row in mine})}
        print(f"{copy:>26}  {len(mine):>7}  {endings.get('time', 0):>8}  {statistics.median(row[5] for row in mine):>14.1f}  "
              f"{sum(row[7] for row in mine) / seconds * 60:>9.2f}  {sum(row[6] for row in mine) / seconds * 60:>15.2f}  {endings}")


def main():
    from experiments.runs import find_run
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    run = find_run(words[0])
    room = options.get("room", "off") == "on"
    each = int(options.get("each", 50 if room else 25))
    if options.get("copies", "all") == "all":
        models = sorted(run.glob("model_at_*_minutes.zip"), key=minutes_of) + [run / "model.zip"]
    else:
        models = [run / options["copies"]] if options["copies"] != "end" else [run / "model.zip"]
    if "only" in options:
        wanted = options["only"].split(",")
        models = [model for model in models if str(minutes_of(model) if minutes_of(model) is not None else "end") in wanted]
    seed = int(options.get("seed", SEED))
    lowest = 1 if options.get("health") == "random" else 7   # health=random: rooms begin at 1 to 7 (log run 119)
    tasks = [(str(run), str(model), each, seed) + ((lowest,) if room else ()) for model in models]
    with multiprocessing.get_context("spawn").Pool(min(len(tasks), 16)) as workers:
        rows = [row for part in workers.map(play_room if room else play, tasks) for row in part]
    out = run / options.get("out", ("nose-room-test-random-health.csv" if lowest < 7 else "nose-room-test.csv") if room else "battle-test.csv")
    with open(out, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    (room_table if room else table)(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
