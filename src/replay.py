"""Records a run as button presses and verifies that it plays back the same.

Implements R-010: a replay must reach every fingerprint recorded in it when
played from its stated start on the ROM and emulator core it names.

Verify a file from the repository root:
    venv/bin/python -m src.replay verify tests/data/first_steps.replay.json
"""

import json
import sys
from pathlib import Path

from src.constants import constant
from src.emulator import POWER_ON, Emulator, button_names, file_sha256, rom_path


class Recorder:
    """Wraps a freshly started emulator and writes down every button press."""

    def __init__(self, emulator):
        if emulator.frame:
            raise ValueError("recording must begin at power-on")
        self.emulator = emulator
        self._spacing = constant("replay_checkpoint_frames")
        self._inputs = []
        self._checkpoints = []

    def step(self, buttons=(), frames=1):
        buttons = sorted(buttons)
        for _ in range(frames):
            self.emulator.step(buttons)
            if self._inputs and self._inputs[-1][0] == buttons:
                self._inputs[-1][1] += 1
            else:
                self._inputs.append([buttons, 1])
            if self.emulator.frame % self._spacing == 0:
                self._checkpoints.append([self.emulator.frame, self.emulator.fingerprint()])

    def finish(self):
        """The replay, ready to be saved."""
        return {
            "format": constant("replay_format_version"),
            "rom_sha256": self.emulator.rom_sha256,
            "core_sha256": self.emulator.core_sha256,
            "start": POWER_ON,
            "frames": self.emulator.frame,
            "inputs": self._inputs,
            "checkpoints": self._checkpoints,
            "end": self.emulator.fingerprint(),
        }


def save(replay, path):
    lines = ",\n    ".join(json.dumps(item) for item in replay["inputs"])
    marks = ",\n    ".join(json.dumps(item) for item in replay["checkpoints"])
    head = {k: v for k, v in replay.items() if k not in ("inputs", "checkpoints", "end")}
    body = json.dumps(head, indent=2)[:-2]
    Path(path).write_text(
        f'{body},\n  "inputs": [\n    {lines}\n  ],\n  "checkpoints": [\n    {marks}\n  ],\n'
        f'  "end": {json.dumps(replay["end"])}\n}}\n'
    )


def load(path):
    return json.loads(Path(path).read_text())


def structure_problems(replay, rom=None):
    """Problems that can be seen without playing the replay."""
    problems = []
    spacing = constant("replay_checkpoint_frames")
    if replay.get("format") != constant("replay_format_version"):
        problems.append(f"replay format is {replay.get('format')}, not {constant('replay_format_version')}")
        return problems
    if replay["start"] != POWER_ON:
        problems.append(f"replay starts from {replay['start']!r}; only {POWER_ON!r} is supported")
    rom = Path(rom) if rom else rom_path()
    if not rom.is_file():
        problems.append(f"ROM not found at {rom}")
    elif replay["rom_sha256"] != file_sha256(rom):
        problems.append("the replay names a different ROM from the one in use")
    known = set(button_names())
    for buttons, frames in replay["inputs"]:
        if set(buttons) - known:
            problems.append(f"unknown buttons in replay: {sorted(set(buttons) - known)}")
        if not isinstance(frames, int) or frames < 1:
            problems.append(f"a button press lasts {frames!r} frames")
    if not problems and sum(frames for _, frames in replay["inputs"]) != replay["frames"]:
        problems.append("the button presses do not add up to the stated number of frames")
    expected = list(range(spacing, replay["frames"] + 1, spacing))
    if [frame for frame, _ in replay["checkpoints"]] != expected:
        problems.append(f"a fingerprint is required every {spacing} frames; some are missing or misplaced")
    return problems


class Playback:
    """Plays a replay a few frames at a time, checking fingerprints as it goes."""

    def __init__(self, replay, emulator):
        self.replay = replay
        self.emulator = emulator
        self.problems = []
        if emulator.core_sha256 != replay["core_sha256"]:
            self.problems.append("the replay names a different emulator core from the one in use")
        self._checkpoints = dict(map(tuple, replay["checkpoints"]))
        self._frames = (buttons for buttons, frames in replay["inputs"] for _ in range(frames))

    @property
    def finished(self):
        return bool(self.problems) or self.emulator.frame >= self.replay["frames"]

    def advance(self, frames=1):
        """Play up to this many frames; stops at the first fingerprint that does not match."""
        for _ in range(frames):
            if self.finished:
                return
            self.emulator.step(next(self._frames))
            frame = self.emulator.frame
            if frame in self._checkpoints and self.emulator.fingerprint() != self._checkpoints[frame]:
                self.problems.append(f"fingerprint at frame {frame} did not match")
            elif frame == self.replay["frames"] and self.emulator.fingerprint() != self.replay["end"]:
                self.problems.append(f"fingerprint at the end (frame {frame}) did not match")


def verify(replay, rom=None):
    """Check R-010: play the replay from its start and return every problem found."""
    problems = structure_problems(replay, rom)
    if problems:
        return problems
    with Emulator(rom) as emulator:
        playback = Playback(replay, emulator)
        while not playback.finished:
            playback.advance(constant("replay_checkpoint_frames"))
        return playback.problems


def main(arguments):
    if len(arguments) != 2 or arguments[0] != "verify":
        print(__doc__)
        return 2
    problems = verify(load(arguments[1]))
    for problem in problems:
        print("FAILED:", problem)
    if not problems:
        print("verified: the replay reached every recorded fingerprint")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
