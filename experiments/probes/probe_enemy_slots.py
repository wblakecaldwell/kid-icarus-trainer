"""Where the game keeps its enemies: memory addresses that follow the enemies the sprite table draws.

Run from the repository root:
    venv/bin/python -m experiments.probes.probe_enemy_slots [FRAMES]

Diagnostic to identify enemy object table slots in NES RAM for structured enemy observations.
The real stage 1 from its start, Pit pressing nothing, for FRAMES frames (900 unless told
otherwise). Every frame it reads memory and the sprite table (page 0x0200: 64 entries of y, tile,
attributes, x). Sprites at the top of the screen (the score and hearts) and those within Pit's own box are
left out; what is left is taken to be enemies. Then, for every address and every small offset, it counts the
frames on which that address plus the offset equals the across (or down) position of some enemy sprite, and
prints the addresses that match most often. Nothing learns and nothing is judged.
"""

import sys
from collections import Counter

import numpy as np
import yaml

from experiments.play_real import stage_env

HUD_BELOW = 32        # sprites with y under this are the score and hearts display (seen at y 16 and 24)


def ram(emulator):
    memory = emulator.memory()
    return np.frombuffer(bytes(memory[0]) + bytes(memory[0x400]), np.uint8)


def enemy_sprites(memory):
    """(x, y) of each sprite that is not the display and not on Pit."""
    pit_x, pit_y = int(memory[0x723]), int(memory[0x720])
    found = []
    for slot in range(64):
        y, tile, attributes, x = (int(v) for v in memory[0x200 + 4 * slot:0x204 + 4 * slot])
        if y >= 0xEF or y < HUD_BELOW:
            continue
        if -4 <= x - pit_x <= 20 and -36 <= y - pit_y <= 20:
            continue
        found.append((x, y))
    return found


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    saved = yaml.safe_load(open("experiments/train_gym/runs/022-long_caves/config.yaml"))
    env, _ = stage_env(saved)
    env.reset(seed=100)
    records = []
    for _ in range(frames):
        env.emulator.step((), 1)
        memory = ram(env.emulator)
        records.append((memory.copy(), enemy_sprites(memory)))
    env.close()
    with_enemies = [(m, s) for m, s in records if s]
    print(f"{len(records)} frames, {len(with_enemies)} with enemy sprites; most at once:",
          max(len(s) for _, s in records))
    for axis, name in ((0, "across"), (1, "down")):
        score = Counter()
        for memory, sprites in with_enemies:
            values = {v[axis] for v in sprites}
            for offset in range(-16, 17):
                hits = np.isin((memory.astype(int) + offset) % 256, list(values))
                for address in np.nonzero(hits)[0]:
                    score[(int(address), offset)] += 1
        best = [(a, o, n) for (a, o), n in score.most_common(400) if 0x200 > a or a >= 0x300]   # not the sprite table itself
        print(f"\naddresses following an enemy's {name} position (address, offset, frames of {len(with_enemies)}):")
        seen = set()
        for a, o, n in best:
            if a in seen:
                continue
            seen.add(a)
            print(f"  0x{a:04X} {o:+d}: {n}")
            if len(seen) >= 16:
                break


if __name__ == "__main__":
    main()
