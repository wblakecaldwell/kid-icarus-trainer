"""How fast does the emulator run with no window, alone and in parallel?

Run from the repository root:
    venv/bin/python experiments/probes/probe_speed.py

Each worker is its own process, starts stage 1-1, then holds Right for a fixed
number of frames. Speeds are frames of game time per second of real time; the
console runs at about 60. No seed is used. Timings vary run to run.
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Game, start_game  # noqa: E402

FRAMES = 20000


def worker(read_screen_and_memory):
    game = Game()
    start_game(game)
    began = time.perf_counter()
    for _ in range(FRAMES // 4):
        game.step("RIGHT", frames=4)
        if read_screen_and_memory:
            game.screen()
            game.ram()
    return FRAMES / (time.perf_counter() - began)


def main():
    print("cores:", mp.cpu_count())
    print(f"1 worker, stepping only: {worker(False):,.0f} frames per second")
    print(f"1 worker, reading screen and memory every 4th frame: {worker(True):,.0f} frames per second")
    for count in (2, 4, 8, 12, 16):
        with mp.get_context("spawn").Pool(count) as pool:
            began = time.perf_counter()
            pool.map(worker, [True] * count)
            total = count * FRAMES / (time.perf_counter() - began)
        print(f"{count} workers, reading screen and memory: {total:,.0f} frames per second in total, "
              f"{total / count:,.0f} each (includes start-up)")

    try:
        first = Game()
        second = Game()  # both kept alive at once
        print("second emulator in one process: allowed", first is not second)
    except Exception as error:  # the library raises a plain RuntimeError
        print("second emulator in one process: refused:", error)


if __name__ == "__main__":
    main()
