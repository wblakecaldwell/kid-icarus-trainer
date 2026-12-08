"""Reads what is happening in the game from its memory.

Implements R-012 (a death is reported when, and only when, a life has ended)
R-013 (health, position and height are the game's own) and R-015 (a stage is
reported cleared when, and only when, the stage number goes up by one). Every
address and value comes from rules/constants.yaml. Checked in stage 1-1 only.

Known limit (KI-60): height is for upward-scrolling stages, and is to be
trusted only while it changes smoothly. In the exit doorway it jumps about for
a few frames, and on the score screen that follows it reads one screen.
"""

from dataclasses import dataclass

from src.constants import constant

PLAYING, DYING, GONE, OTHER = "playing", "dying", "gone", "other"


@dataclass(frozen=True)
class GameState:
    health: int
    x: int  # across the screen, in pixels from the left
    y: int  # down the screen, in pixels from the top
    height: int  # pixels climbed since the stage began
    status: str  # playing, dying, gone or other
    stage: int  # the game's own stage number, counting from 0

    def describe(self):
        return (f"stage {self.stage}  {self.status}  health {self.health}  "
                f"height {self.height}  position {self.x}, {self.y}")


def _byte(memory, address):
    """One byte from the emulator's memory blocks, which are keyed by start address."""
    for start, block in memory.items():
        if start <= address < start + len(block):
            return block[address - start]
    raise KeyError(f"address {address} is not in the emulator's memory")


def _status(value):
    names = {constant("status_playing"): PLAYING, constant("status_dying"): DYING, constant("status_gone"): GONE}
    return names.get(value, OTHER)


def from_memory(memory):
    """The game's state, given memory as src.emulator.Emulator.memory() returns it."""
    screen = constant("screen_height_pixels")
    screens = _byte(memory, constant("address_screens_climbed"))
    scroll = _byte(memory, constant("address_scroll_y"))
    return GameState(
        health=_byte(memory, constant("address_health")),
        x=_byte(memory, constant("address_player_x")),
        y=_byte(memory, constant("address_player_y")),
        height=(screens - 1) * screen + (screen - 1 - scroll) % screen - 1,
        status=_status(_byte(memory, constant("address_player_status"))),
        stage=_byte(memory, constant("address_stage")),
    )


def read(emulator):
    return from_memory(emulator.memory())


def died(before, after):
    """Check R-012: the player was playing a moment ago and his life has now ended."""
    return before.status == PLAYING and after.status in (DYING, GONE)


def cleared(before, after):
    """Check R-015: the game's stage number has just gone up by one."""
    return after.stage == before.stage + 1
