"""Does the game replay the same way every time? Do snapshots restore exactly?

Run from the repository root:
    venv/bin/python experiments/probes/probe_determinism.py

Checks, each with fixed inputs (seed 1 for the button series):
  1. Two separate processes from power-on reach the same fingerprints.
  2. A snapshot restored in the same process replays to the same fingerprint.
  3. A snapshot restored in a different process replays to the same fingerprint.
  4. Extra idle frames on the title screen: how much of memory, and does the
     screen, differ after the same 1,200 frames of play?
"""

import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Game, scripted_play, start_game  # noqa: E402

SEED = 1


def run_from_boot(extra_idle=0):
    game = Game()
    marks = []
    for frame in (1, 60, 400):
        game.step(frames=frame - game.frame)
        marks.append(game.digest())
    game.step(frames=extra_idle)
    game.step("START", frames=4)
    game.step(frames=60)
    game.step("START", frames=4)
    game.step(frames=320)
    marks.append(game.digest())
    scripted_play(game, SEED)
    marks.append(game.digest())
    marks.append(game.ram().hex())
    marks.append(hashlib.sha256(game.screen().tobytes()).hexdigest())
    return game, marks


def child(mode, arg):
    if mode == "boot":
        _, marks = run_from_boot(int(arg))
        print(" ".join(marks))
    elif mode == "restore":
        game = Game()
        game.load(Path(arg).read_bytes())
        scripted_play(game, SEED + 1)
        print(game.digest())


def spawn(mode, arg):
    done = subprocess.run([sys.executable, __file__, mode, str(arg)], capture_output=True, text=True, check=True)
    return done.stdout.strip().splitlines()[-1]


def main():
    first, second = spawn("boot", 0), spawn("boot", 0)
    print("1. two processes from power-on:", "SAME" if first == second else "DIFFERENT")
    print("   fingerprints at frame 1, 60, 400, stage start, after play:", " ".join(first.split()[:5]))

    game = Game()
    start_game(game)
    scripted_play(game, SEED, steps=40)
    state = game.save()
    print("   snapshot size in bytes:", len(state))
    scripted_play(game, SEED + 1)
    expected = game.digest()
    game.load(state)
    scripted_play(game, SEED + 1)
    print("2. snapshot restored in the same process:", "SAME" if game.digest() == expected else "DIFFERENT")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".state") as handle:
        handle.write(state)
        handle.flush()
        other = spawn("restore", handle.name)
    print("3. snapshot restored in another process:", "SAME" if other == expected else "DIFFERENT")

    base_ram, base_screen = first.split()[5:7]
    for idle in (1, 2, 7, 60, 256):
        ram, screen = spawn("boot", idle).split()[5:7]
        differing = sum(a != b for a, b in zip(bytes.fromhex(base_ram), bytes.fromhex(ram)))
        print(f"4. {idle} extra idle frames on the title screen: {differing} of 2048 memory bytes differ,",
              "screen same" if screen == base_screen else "screen different")

if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(sys.argv[1], sys.argv[2])
    else:
        main()
