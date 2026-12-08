"""Direct checks of a few game facts on our ROM, at the start of stage 1-1.

Run from the repository root:
    venv/bin/python experiments/probes/probe_game_facts.py

No seed: every input is fixed. Prints one line per check.
"""

import gzip
import sys
from pathlib import Path

import stable_retro as retro

sys.path.insert(0, str(Path(__file__).parent))
from common import Game, start_game  # noqa: E402

HEALTH, STAGE, SCORE, HEARTS, FRAME_COUNTER, PLAYER_Y, PLAYER_X = 0xA6, 0x130, 0x131, 0x14A, 0x14, 0x720, 0x723


def main():
    game = Game()
    print("memory blocks the emulator exposes (start address: bytes):",
          {hex(k): len(bytes(v)) for k, v in sorted(game.data.memory.blocks.items())}
          if game.ram() else None)
    start_game(game)
    start = game.save()
    ram = game.ram()
    print(f"at the start of stage 1-1: health {ram[HEALTH]}, stage byte {ram[STAGE]}, "
          f"score bytes {ram[SCORE:SCORE + 3].hex()}, hearts bytes {ram[HEARTS:HEARTS + 2].hex()}, "
          f"x {ram[PLAYER_X]}, y {ram[PLAYER_Y]}")

    trace = []
    for _ in range(10):
        game.step(frames=1)
        trace.append(game.ram()[FRAME_COUNTER])
    print("0x0014 over 10 idle frames:", trace)

    xs = []
    for _ in range(8):
        game.step("RIGHT", frames=4)
        xs.append(game.ram()[PLAYER_X])
    print("0x0723 while holding Right, every 4 frames:", xs)
    xs = []
    for _ in range(6):
        game.step(frames=4)
        xs.append(game.ram()[PLAYER_X])
    print("0x0723 while idle:", xs)

    game.load(start)
    ys = []
    for frame in range(48):
        game.step(*(("A",) if frame < 12 else ()), frames=1)
        ys.append(game.ram()[PLAYER_Y])
    print("0x0720 during a jump (A held 12 frames), every 4th frame:", ys[::4])

    game.load(start)
    game.step(frames=10)
    before = game.ram()
    game.step(frames=60)
    running = sum(a != b for a, b in zip(before, game.ram()))
    game.load(start)
    game.step(frames=10)
    game.step("START", frames=2)
    game.step(frames=60)
    before = game.ram()
    game.step(frames=60)
    paused = sum(a != b for a, b in zip(before, game.ram()))
    print(f"memory bytes changing over 60 idle frames: {running} normally, {paused} after pressing Start")

    bundled = gzip.open(retro.data.get_file_path("KidIcarus-Nes-v0", "Level1.state")).read()
    game.load(bundled)
    game.step(frames=2)
    theirs = game.ram()
    game.load(start)
    game.step(frames=2)
    ours = game.ram()
    same = all(theirs[a] == ours[a] for a in (HEALTH, STAGE, PLAYER_X, PLAYER_Y, HEARTS, SCORE))
    print(f"bundled Level1.state on our ROM: loads, {len(bundled)} bytes; health, stage, position, hearts and score "
          f"{'match' if same else 'do not match'} our own stage start; "
          f"{sum(a != b for a, b in zip(theirs, ours))} of 2048 memory bytes differ")
    game.step("RIGHT", frames=40)
    game.load(bundled)
    game.step("RIGHT", frames=42)
    print("  after the bundled state and 42 frames of Right, x =", game.ram()[PLAYER_X])


if __name__ == "__main__":
    main()
