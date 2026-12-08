"""Opens a window and plays a replay, with sound, at the speed the console runs.

From the repository root:
    venv/bin/python -m src.watch tests/data/first_steps.replay.json
    venv/bin/python -m src.watch --no-sound tests/data/first_steps.replay.json
    venv/bin/python -m src.watch --state tests/data/climb_and_fall.replay.json

--state shows the game's stage number, health, height, position and whether the
player is playing, dying or gone in the window's title bar, and prints each
death and each cleared stage.

Implements R-011: the window plays the game's sound unless --no-sound is given.
The replay is checked against its fingerprints as it plays, and the result is
printed when it ends. Escape closes the window early.
"""

import sys
import threading
import time
from collections import deque

from src import replay as replays
from src import state as states
from src.constants import constant
from src.emulator import Emulator

NO_SOUND = "--no-sound"
SHOW_STATE = "--state"


class SoundFeed:
    """Holds the game's sound between the emulator making it and the speakers taking it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._chunks = deque()
        self.received = 0  # bytes put in
        self.taken = 0  # bytes of real sound handed out
        self.silence = 0  # bytes of silence handed out because nothing was waiting

    def put(self, data):
        with self._lock:
            if data:
                self._chunks.append(bytes(data))
                self.received += len(data)

    def take(self, limit, when_empty):
        """Up to `limit` bytes of waiting sound; if none is waiting, `when_empty` bytes of silence."""
        with self._lock:
            out = bytearray()
            while self._chunks and len(out) < limit:
                chunk = self._chunks.popleft()
                room = limit - len(out)
                out += chunk[:room]
                if len(chunk) > room:
                    self._chunks.appendleft(chunk[room:])
            if out:
                self.taken += len(out)
                return bytes(out)
            self.silence += when_empty
            return bytes(when_empty)


def sound_problems(feed, sound_on):
    """Check R-011: with sound on, the game's sound must have reached the speakers."""
    if not sound_on:
        return []
    if not feed.received:
        return ["sound was on but the game's sound never reached the window"]
    if not feed.taken:
        return ["sound was on but none of the game's sound was played"]
    return []


def _make_source(feed, first, rate):
    """Wrap the feed as something the window library can play."""
    from pyglet.media.codecs.base import AudioData, AudioFormat, StreamingSource

    class GameSound(StreamingSource):
        def __init__(self):
            self.audio_format = AudioFormat(
                channels=first.shape[1], sample_size=first.dtype.itemsize * 8, sample_rate=int(rate))
            self._at = 0.0

        def get_audio_data(self, num_bytes, compensation_time=0.0):
            data = feed.take(num_bytes, first.nbytes)
            duration = len(data) / self.audio_format.bytes_per_second
            block = AudioData(data, len(data), self._at, duration, [])
            self._at += duration
            return block

    return GameSound()


def main(arguments):
    sound_on = NO_SOUND not in arguments
    show_state = SHOW_STATE in arguments
    paths = [a for a in arguments if a not in (NO_SOUND, SHOW_STATE)]
    if len(paths) != 1:
        print(__doc__)
        return 2
    replay = replays.load(paths[0])
    problems = replays.structure_problems(replay)
    if problems:
        for problem in problems:
            print("FAILED:", problem)
        return 1

    import pyglet  # imported here so that nothing else needs a display

    emulator = Emulator()
    playback = replays.Playback(replay, emulator)
    rate = emulator.frame_rate()
    lead = constant("watch_lead_seconds")
    feed = SoundFeed()
    pictures = deque()  # (frame number, picture, state), waiting for their moment
    showing = [emulator.screen(), 0]  # the picture on screen and its frame number
    title = f"Replay: {paths[0]}"
    last_state = [states.read(emulator)]

    def produce(until_seconds):
        """Run the game ahead to this moment, keeping its pictures and sound."""
        while not playback.finished and emulator.frame < until_seconds * rate:
            playback.advance()
            pictures.append((emulator.frame, emulator.screen(), states.read(emulator) if show_state else None))
            if sound_on:
                feed.put(emulator.audio().tobytes())

    produce(1 / rate)
    first_sound = emulator.audio()
    produce(lead)

    height, width, _ = showing[0].shape
    scale = constant("watch_window_scale")
    window = pyglet.window.Window(width * scale, height * scale, caption=title)

    began = time.perf_counter()
    if sound_on:
        player = pyglet.media.Player()
        player.queue(_make_source(feed, first_sound, emulator.audio_rate()))
        player.play()

        def clock():
            return player.time
    else:
        def clock():
            return time.perf_counter() - began

    reported = []

    def report():
        """Print the outcome once, before the window goes away."""
        if reported:
            return
        reported.append(True)
        shown, seconds = showing[1], time.perf_counter() - began
        print(f"showed {shown} of {replay['frames']} frames in {seconds:.1f} seconds "
              f"({shown / seconds:.1f} frames per second; the console runs at {rate:.1f})")
        if sound_on:
            print(f"sound: {feed.taken} bytes played, {feed.silence} bytes of silence filled in")
        failures = playback.problems + sound_problems(feed, sound_on)
        for problem in failures:
            print("FAILED:", problem)
        if emulator.frame == replay["frames"] and not failures:
            print("verified: the replay reached every recorded fingerprint")
        sys.stdout.flush()

    def update(_):
        now = clock()
        produce(now + lead)
        seen = None
        while pictures and pictures[0][0] <= now * rate:
            showing[1], showing[0], seen = pictures.popleft()
            if seen and states.died(last_state[0], seen):
                print(f"frame {showing[1]}: death reported ({seen.describe()})")
            if seen and states.cleared(last_state[0], seen):
                print(f"frame {showing[1]}: stage cleared ({seen.describe()})")
            last_state[0] = seen or last_state[0]
        if seen:
            window.set_caption(f"{seen.describe()}  |  frame {showing[1]}")
        if playback.finished and not pictures and not reported:
            report()
            pyglet.clock.schedule_once(lambda _: pyglet.app.exit(), constant("watch_linger_seconds"))

    @window.event
    def on_close():
        report()

    @window.event
    def on_draw():
        window.clear()
        image = pyglet.image.ImageData(width, height, "RGB", showing[0].tobytes(), pitch=-width * 3)
        image.blit(0, 0, width=window.width, height=window.height)

    pyglet.clock.schedule_interval(update, 1 / rate)
    pyglet.app.run()
    report()
    if sound_on:
        player.pause()
        player.delete()
    emulator.close()
    return 1 if playback.problems + sound_problems(feed, sound_on) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
