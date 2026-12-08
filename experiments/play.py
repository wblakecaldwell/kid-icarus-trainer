"""Opens the game in a window for interactive manual play from the start of stage 1.

Run from the repository root:
    venv/bin/python -m experiments.play

Keys: arrow keys to move, aim up and crouch; Z jumps (the A button); X shoots
(the B button); Enter is Start; Tab is Select; R goes back to the start of
stage 1; Escape closes the window. The game runs at the console's own speed.
The title bar shows the buttons held and the state reader's readings. There is
no sound. Nothing is recorded or judged.
"""

import time

from src import state as states
from src.constants import constant
from src.emulator import Emulator

START = (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320))


def main():
    import pyglet
    from pyglet.window import key

    emulator = Emulator()
    for buttons, frames in START:
        emulator.step(buttons, frames)
    stage_start = emulator.save()
    buttons_for = {"UP": key.UP, "DOWN": key.DOWN, "LEFT": key.LEFT, "RIGHT": key.RIGHT,
                   "A": key.Z, "B": key.X, "START": key.ENTER, "SELECT": key.TAB}

    height, width, _ = emulator.screen().shape
    scale = constant("watch_window_scale")
    window = pyglet.window.Window(width * scale, height * scale, caption="Kid Icarus")
    keys = key.KeyStateHandler()
    window.push_handlers(keys)
    rate = emulator.frame_rate()
    clock = {"began": time.perf_counter(), "frames": 0}

    def update(_):
        if keys[key.R]:
            emulator.load(stage_start)
        held = tuple(name for name, code in buttons_for.items() if keys[code])
        # step as many frames as real time has passed, so a slow moment in the window does not slow the game
        due = int((time.perf_counter() - clock["began"]) * rate)
        for _ in range(min(due - clock["frames"], 4)):
            emulator.step(held)
        clock["frames"] = due
        window.set_caption(f"{'+'.join(held) or 'nothing':16s}  |  {states.read(emulator).describe()}")

    @window.event
    def on_draw():
        window.clear()
        frame = emulator.screen()
        pyglet.image.ImageData(width, height, "RGB", frame.tobytes(), pitch=-width * 3).blit(
            0, 0, width=window.width, height=window.height)

    pyglet.clock.schedule_interval(update, 1 / 120)
    pyglet.app.run()
    emulator.close()


if __name__ == "__main__":
    main()
