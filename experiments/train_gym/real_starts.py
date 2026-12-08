"""Part-way starts on the real stage 1, for training (D-040, log run 120).

Saves mid-stage Stage-1 snapshots just below high-mortality zones (~700 px red fliers,
~1,350 px below the nose-room door, and ~2,400 px below the exit gap) for historical reference.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.real_starts [each=5]

For each height it takes EACH attempts from experiment 034's hour on stage 1 (log run 111) that climbed at least
150 pixels past it, plays each again from its recorded buttons, and saves the game at the first choice after which
Pit stands (playing, not rising or falling) at or above the height. The game plays the same buttons the same way
(play_real's films have always matched their records). Saved games and an index go to pools/real-stage1-starts/, beside the
gym's pools and, like them, outside git. An experiment tool; nothing here is a result.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "pools" / "real-stage1-starts"
HEIGHTS = (700, 1350, 2400)
SOURCE = ("034", "model_at_30_minutes")


def main():
    from experiments.play_real import stage_env, where
    from experiments.record_video import VIDEOS
    from experiments.runs import find_run
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    each = int(options.get("each", 5))
    run = find_run(SOURCE[0])
    record = json.loads((VIDEOS / f"{run.name}-real-stage1-{SOURCE[1]}-attempts.json").read_text())
    env, _ = stage_env(yaml.safe_load((run / "config.yaml").read_text()))
    env.config["stall_step_limit"] = env.config["episode_step_limit"] = 10 ** 9
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for height in HEIGHTS:
        chosen = [attempt for attempt in record["attempts"] if attempt["climbed"] >= height + 150][:each]
        for attempt in chosen:
            env.reset()
            before = None
            for number, action in enumerate(attempt["buttons"]):
                env.step(np.array(action))
                reading = env.reading
                climbed = env.best_altitude - env.first_altitude
                standing = before is not None and reading.status == before.status and reading.y == before.y and str(reading.status) == "playing"
                before = reading
                if climbed >= height and standing:
                    name = f"{height}-attempt-{attempt['number']}.state"
                    (OUT / name).write_bytes(env.emulator.save())
                    index.append({"file": name, "height": height, "climbed": int(climbed), "attempt": attempt["number"],
                                  "choice": number, "x": int(reading.x), "y": int(reading.y), "health": int(reading.health),
                                  "where": where(env)})
                    print(f"{height}: attempt {attempt['number']}, choice {number}, climbed {climbed}, health {reading.health}")
                    break
            else:
                print(f"{height}: attempt {attempt['number']} never stood at that height; left out")
    (OUT / "index.json").write_text(json.dumps({"source": f"{run.name} {SOURCE[1]}", "starts": index}, indent=1))
    env.close()
    print(f"saved {len(index)} starts in {OUT}")


if __name__ == "__main__":
    main()
