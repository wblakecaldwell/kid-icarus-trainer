"""Plays only the last part of a replay in a window, with sound and the state readout.

Run from the repository root:
    venv/bin/python experiments/watch_tail.py REPLAY_FILE SECONDS

It runs the replay silently and at full speed up to SECONDS before its end,
checking fingerprints on the way, then shows the rest at normal speed. A
convenience for looking at one moment again; it borrows the sound feed from
src/watch.py. Making this an option of the watch window itself would be
foundation work and need a spec.
"""

import sys
import time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import replay as replays  # noqa: E402
from src import state as states  # noqa: E402
from src.constants import constant  # noqa: E402
from src.emulator import Emulator  # noqa: E402
from src.watch import SoundFeed, _make_source  # noqa: E402


def main():
    import pyglet

    replay, seconds = replays.load(sys.argv[1]), float(sys.argv[2])
    emulator = Emulator()
    playback = replays.Playback(replay, emulator)
    rate, lead = emulator.frame_rate(), constant("watch_lead_seconds")
    skip = max(0, replay["frames"] - int(seconds * rate))
    playback.advance(skip)
    print(f"skipped to frame {emulator.frame} of {replay['frames']}; problems so far: {playback.problems or 'none'}")

    feed, pictures = SoundFeed(), deque()
    showing = [emulator.screen(), emulator.frame, states.read(emulator)]

    def produce(until):
        while not playback.finished and emulator.frame - skip < until * rate:
            playback.advance()
            pictures.append((emulator.frame, emulator.screen(), states.read(emulator)))
            feed.put(emulator.audio().tobytes())

    produce(1 / rate)
    first_sound = emulator.audio()
    produce(lead)
    height, width, _ = showing[0].shape
    scale = constant("watch_window_scale")
    window = pyglet.window.Window(width * scale, height * scale, caption="Replay")
    player = pyglet.media.Player()
    player.queue(_make_source(feed, first_sound, emulator.audio_rate()))
    player.play()
    done = []

    def update(_):
        now = player.time
        produce(now + lead)
        while pictures and pictures[0][0] - skip <= now * rate:
            frame, picture, seen = pictures.popleft()
            if states.died(showing[2], seen):
                print(f"frame {frame}: death reported ({seen.describe()})")
            if states.cleared(showing[2], seen):
                print(f"frame {frame}: stage cleared ({seen.describe()})")
            showing[:] = [picture, frame, seen]
            window.set_caption(f"{seen.describe()}  |  frame {frame}")
        if playback.finished and not pictures and not done:
            done.append(True)
            print("replay ended;", "FAILED: " + "; ".join(playback.problems) if playback.problems else "every fingerprint matched")
            sys.stdout.flush()
            pyglet.clock.schedule_once(lambda _: pyglet.app.exit(), constant("watch_linger_seconds"))

    @window.event
    def on_draw():
        window.clear()
        pyglet.image.ImageData(width, height, "RGB", showing[0].tobytes(), pitch=-width * 3).blit(
            0, 0, width=window.width, height=window.height)

    pyglet.clock.schedule_interval(update, 1 / rate)
    pyglet.app.run()
    player.pause()
    emulator.close()


if __name__ == "__main__":
    main()
