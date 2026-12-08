"""How close each kind of enemy must be to hurt Pit, measured from recorded attempts on the real stage 1.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_hit_boxes RUN COPY [attempts=N] [file=ATTEMPTS_JSON]

Empirical measurement of per-enemy-kind collision hitboxes across the game's hit-test routines
(0xDA09 and related routines).

It plays recorded attempts again (the attempts file play_real writes beside the videos), one frame at a time
with the buttons each choice held. Before every frame it reads the table of objects from 0x0700 (8-byte
entries: byte 0 down, byte 1 kind, byte 3 across; Pit is the entry at 0x0720). When Pit's health drops on a
frame and he was not flashing (0x0728 is 0) and not dying, that is a hit; the object nearest him, by the
larger of the across gap and the down gap, is taken to be what hit him. Gaps are measured as the game's test
at 0xDA09 measures them: across, the object's position less his; down, the object's position less his down
position less 4. For each kind it prints how many hits, and the largest gaps across and down at a hit. Then,
for each kind, how many frames had one of that kind inside that box with no hit (when he could be hit). Nothing
learns and nothing is judged.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from experiments.play_real import stage_env
from experiments.runs import find_run

TABLE, PIT = range(0x700, 0x800, 8), 0x720
EMPTY = (0, 248)
VIDEOS = Path(__file__).resolve().parents[3] / "videos"


def ram(emulator):
    memory = emulator.memory()
    return np.frombuffer(bytes(memory[0]) + bytes(memory[0x400]), np.uint8)


def signed(a, b):
    return (int(a) - int(b) + 128) % 256 - 128


def objects(memory):
    """(entry, kind, across gap, down gap) of every object in use but Pit."""
    pit_y, pit_x = memory[PIT], memory[PIT + 3]
    out = []
    for base in TABLE:
        if base in (PIT, PIT + 8) or memory[base] in EMPTY:
            continue
        out.append((base, int(memory[base + 1]), signed(memory[base + 3], pit_x), signed(memory[base], int(pit_y) - 4)))
    return out


def can_be_hit(memory):
    return memory[0x728] == 0 and not memory[0x721] & 0x40 and memory[0x721] != 0


def main():
    words = [word for word in sys.argv[1:] if "=" not in word]
    options = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)
    folder = find_run(words[0])
    copy = words[1]
    path = Path(options["file"]) if "file" in options else VIDEOS / f"{folder.name}-real-stage1-{copy}-attempts-50-attempts.json"
    record = json.loads(path.read_text())
    attempts = record["attempts"][:int(options.get("attempts", len(record["attempts"])))]
    saved = yaml.safe_load((folder / "config.yaml").read_text())
    env, _ = stage_env(saved)
    frames = saved["frames_per_step"]
    hits, gaps = Counter(), defaultdict(list)
    near = []          # (kind, |across|, |down|, hit) for objects within 24 pixels both ways, when he could be hit
    for attempt in attempts:
        env.reset(seed=record.get("seed", 100))
        for action in attempt["buttons"]:
            held = env.held(np.array(action))
            for _ in range(frames):
                before = ram(env.emulator)
                env.emulator.step(held, 1)
                after = ram(env.emulator)
                if not can_be_hit(before):
                    continue
                hit = after[0xA6] < before[0xA6]
                seen = objects(before)
                if hit and seen:
                    base, kind, dx, dy = min(seen, key=lambda o: max(abs(o[2]), abs(o[3])))
                    hits[kind] += 1
                    gaps[kind].append((dx, dy))
                for base, kind, dx, dy in seen:
                    if abs(dx) < 24 and abs(dy) < 24:
                        near.append((kind, abs(dx), abs(dy), hit))
    env.close()
    print(f"{len(attempts)} attempts from {path.name}")
    print(f"{'kind':>5} {'hits':>5}  across gap at a hit: least, most   down gap at a hit: least, most")
    boxes = {}
    for kind, count in hits.most_common():
        dxs, dys = [g[0] for g in gaps[kind]], [g[1] for g in gaps[kind]]
        boxes[kind] = (max(abs(v) for v in dxs), max(abs(v) for v in dys))
        print(f"{kind:>5} {count:>5}  {min(dxs):>4} {max(dxs):>4}            {min(dys):>4} {max(dys):>4}")
    print("\nframes with an object of the kind inside that box (|across| <= most, |down| <= most) and no hit:")
    for kind, (ax, ay) in boxes.items():
        inside = [n for n in near if n[0] == kind and n[1] <= ax and n[2] <= ay]
        missed = sum(1 for n in inside if not n[3])
        print(f"{kind:>5}: {len(inside)} frames inside, {missed} without a hit")


if __name__ == "__main__":
    main()
