"""Tries to clear a stage by search, using snapshots and the foundation's state reader.

Run from the repository root:
    venv/bin/python experiments/stage1_search.py SEED TRIES OUTPUT_FOLDER [START_REPLAY]

Without START_REPLAY it begins at the start of stage 1-1. With one, it first
plays that replay to its end and begins from there; the stage 1 clear replay
in tests/data/ ends at the start of the second stage.

It keeps the best snapshot for each small region reached (height and position
across), preferring more health, picks one near the top, presses random buttons
for a short while, and keeps what is new. Anything that looks like leaving the
stage (the player no longer "playing" without having died, a change at 0x0130,
or height jumping by more than a screen either way, which is how a doorway
shows up) is saved, a few for each screen of height. At the end each saved
event is run on for a few seconds to see whether the stage number goes up:
those are trips through the stage's exit. It also counts how often the
reader's height disagrees with the climb added up from scroll movements. This is search, not a trained player: a tool, never a
result (D-006).
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "probes"))
sys.path.insert(0, str(REPO))

from common import Game, start_game, write_png  # noqa: E402

from src import state as states  # noqa: E402

STAGE_BYTE = 0x130
ACTIONS = [(), ("RIGHT",), ("LEFT",), ("A",), ("RIGHT", "A"), ("LEFT", "A"), ("RIGHT", "A"), ("LEFT", "A"), ("B",)]
HOLDS = [8, 16, 16, 24]


def read(game):
    ram = game.ram()
    return states.from_memory({0: ram}), ram


def main():
    seed, tries, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    game = Game()
    if len(sys.argv) > 4:
        import json as _json
        for held, frames in _json.loads(Path(sys.argv[4]).read_text())["inputs"]:
            game.step(*held, frames=frames)
    else:
        start_game(game)
    first, first_ram = read(game)
    print(f"seed {seed} begins at: {first.describe()}", flush=True)

    def cell(reading):
        # how high the player himself is: the height the view has climbed, plus where he stands on screen
        return ((reading.height + 240 - reading.y) // 16, reading.x // 32)

    # each entry: snapshot, reading, frames since the stage began, presses that led there
    archive = {cell(first): (game.save(), first, 0, ())}
    events, deaths, began = [], 0, time.time()
    per_screen, height_checks, height_wrong = {}, 0, 0
    for attempt in range(tries):
        keys = sorted(archive, reverse=True)
        snapshot, reading, frames, presses = archive[keys[min(int(rng.exponential(5)), len(keys) - 1)]]
        game.load(snapshot)
        for _ in range(3):
            action, hold = ACTIONS[rng.integers(len(ACTIONS))], HOLDS[rng.integers(len(HOLDS))]
            presses = presses + ((action, hold),)
            before = reading
            scroll, climbed = game.ram()[0xFD], 0
            for _ in range(hold):
                game.step(*action, frames=1)
                now = game.ram()[0xFD]
                climbed += (scroll - now) % 240
                scroll = now
            reading, ram = read(game)
            if reading.status == states.PLAYING and abs(reading.height - before.height) <= 240:
                height_checks += 1
                height_wrong += reading.height - before.height != climbed
            frames += hold
            if states.died(before, reading):
                deaths += 1
                break
            left = (reading.status != states.PLAYING or ram[STAGE_BYTE] != first_ram[STAGE_BYTE]
                    or abs(reading.height - before.height) > 240)
            if left:
                screen = before.height // 240
                per_screen[screen] = per_screen.get(screen, 0) + 1
                if per_screen[screen] <= 6:
                    events.append({"attempt": attempt, "frames": frames, "from_height": before.height,
                                   "status": reading.status, "stage_byte": ram[STAGE_BYTE],
                                   "height": reading.height, "health": reading.health,
                                   "snapshot": game.save(), "presses": presses})
                break
        else:
            key = cell(reading)
            held = archive.get(key)
            if held is None or (reading.health, -frames) > (held[1].health, -held[2]):
                archive[key] = (game.save(), reading, frames, presses)
        if attempt % 10000 == 0:
            top = archive[max(archive)]
            print(f"seed {seed} try {attempt}: {len(archive)} regions, top {top[1].height} px, health there "
                  f"{top[1].health}, deaths {deaths}, events {len(events)}, {time.time() - began:.0f}s", flush=True)

    exits = []
    for event in events:
        game.load(event["snapshot"])
        stage = game.ram()[STAGE_BYTE]
        game.step(frames=360)
        event["stage_after"] = game.ram()[STAGE_BYTE]
        if event["stage_after"] == stage + 1 or event["stage_after"] == first_ram[STAGE_BYTE] + 1:
            exits.append(event)
    top = archive[max(archive)]
    print(f"seed {seed}: {len(events)} events kept, {len(exits)} of them trips through the exit; height agreed with "
          f"the scroll count in {height_checks - height_wrong} of {height_checks} checks", flush=True)
    summary = {"seed": seed, "tries": tries, "regions": len(archive), "top_height": top[1].height,
               "top_health": top[1].health, "top_frames": top[2], "deaths": deaths,
               "exits": len(exits), "height_checks": height_checks, "height_wrong": height_wrong,
               "exit_from": [(e["from_height"], e["frames"], e["health"]) for e in exits],
               "events": [{k: v for k, v in e.items() if k not in ("snapshot", "presses")} for e in events]}
    (out / f"summary_{seed}.json").write_text(json.dumps(summary, indent=1))
    with open(out / f"search_{seed}.pkl", "wb") as handle:
        pickle.dump({"archive": archive, "events": events}, handle)
    game.load(top[0])
    write_png(out / f"top_{seed}.png", game.screen())
    seen = set()
    for event in events:
        kind = (event["status"], event["stage_byte"], event["from_height"] // 240)
        if kind in seen or len(seen) >= 8:
            continue
        seen.add(kind)
        game.load(event["snapshot"])
        write_png(out / f"event_{seed}_{event['attempt']}_now.png", game.screen())
        game.step(frames=300)
        write_png(out / f"event_{seed}_{event['attempt']}_later.png", game.screen())
    print(f"seed {seed} finished: top {top[1].height} px after {top[2]} frames, health {top[1].health}, "
          f"{deaths} deaths, {len(events)} events")


if __name__ == "__main__":
    main()
