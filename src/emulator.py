"""Runs the game: the one place that starts the emulator and talks to it.

Implements R-009: the game runs only on the adopted Stable-Retro package and
FCEUmm core, and only on the ROM whose fingerprint is in rules/constants.yaml.
The ROM stays outside the repository.
"""

import gc
import hashlib
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.constants import REPO, constant

SYSTEM = "Nes"
ROM_ENV = "KID_ICARUS_ROM"
DEFAULT_ROM = REPO.parent / "Kid Icarus.nes"
POWER_ON = "power-on"


class EmulatorMismatch(RuntimeError):
    """The ROM or the emulator is not the one the project adopted."""


def rom_path():
    """Where the ROM is: the KID_ICARUS_ROM variable, or beside the repository."""
    return Path(os.environ.get(ROM_ENV, DEFAULT_ROM))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def button_names():
    """The console's buttons, in the order the emulator expects them."""
    return [name for name in retro.get_system_info(SYSTEM)["buttons"] if name]


def installed_identity():
    """The emulator package version and core fingerprint actually installed."""
    return version("stable-retro"), file_sha256(retro.get_core_path(SYSTEM))


def identity_problems(package_version, core_sha256, expected_version=None, expected_core_sha256=None):
    """Check R-009: return a problem for each way the emulator differs from the adopted one."""
    expected_version = expected_version or constant("stable_retro_version")
    expected_core_sha256 = expected_core_sha256 or constant("core_sha256")
    problems = []
    if package_version != expected_version:
        problems.append(f"Stable-Retro is {package_version}, not the adopted {expected_version}")
    if core_sha256 != expected_core_sha256:
        problems.append(f"emulator core fingerprint is {core_sha256}, not the adopted {expected_core_sha256}")
    return problems


def rom_problems(path, expected_sha256=None):
    """Return a problem if the ROM is missing or is not the one the project uses."""
    path = Path(path)
    if not path.is_file():
        return [f"ROM not found at {path}; it lives outside the repository (set {ROM_ENV} to point at it)"]
    actual = file_sha256(path)
    expected_sha256 = expected_sha256 or constant("rom_sha256")
    return [] if actual == expected_sha256 else [f"ROM fingerprint is {actual}, not the expected {expected_sha256}"]


def audio_problems(samples):
    """Return a problem if a frame's sound is malformed or silent."""
    samples = np.asarray(samples)
    if samples.ndim != 2 or not len(samples) or not np.issubdtype(samples.dtype, np.signedinteger):
        return [f"sound has the wrong form: shape {samples.shape}, type {samples.dtype}"]
    return [] if samples.any() else ["the sound is silent"]


class Emulator:
    """One running game, started from power-on. Only one may exist in a process at a time."""

    def __init__(self, rom=None):
        rom = Path(rom) if rom else rom_path()
        problems = rom_problems(rom) + identity_problems(*installed_identity())
        if problems:
            raise EmulatorMismatch("; ".join(problems))
        self.rom_sha256 = file_sha256(rom)
        self.core_sha256 = installed_identity()[1]
        self._order = retro.get_system_info(SYSTEM)["buttons"]
        self._emu = retro.RetroEmulator(str(rom))
        self._data = retro.data.GameData()
        self._emu.configure_data(self._data)
        self.frame = 0

    def step(self, buttons=(), frames=1):
        """Hold the named buttons for a number of frames."""
        unknown = set(buttons) - set(button_names())
        if unknown:
            raise ValueError(f"unknown buttons: {sorted(unknown)}")
        mask = np.array([name in buttons for name in self._order], dtype=np.uint8)
        for _ in range(frames):
            self._emu.set_button_mask(mask, 0)
            self._emu.step()
            self.frame += 1

    def screen(self):
        """The current picture: rows by columns by red, green, blue."""
        return self._emu.get_screen().copy()

    def frame_rate(self):
        """How many frames the console shows each second."""
        return self._emu.get_screen_rate()

    def audio(self):
        """The sound made during the last frame: one row per sample, one column per speaker."""
        return self._emu.get_audio().copy()

    def audio_rate(self):
        """How many sound samples the console makes each second."""
        return self._emu.get_audio_rate()

    def memory(self):
        """Every block of memory the emulator exposes, keyed by its start address."""
        self._data.update_ram()
        return {start: bytes(block) for start, block in sorted(self._data.memory.blocks.items())}

    def fingerprint(self):
        """A hash of all memory and the screen: two equal fingerprints mean the same moment."""
        digest = hashlib.sha256()
        for block in self.memory().values():
            digest.update(block)
        digest.update(self.screen().tobytes())
        return digest.hexdigest()

    def save(self):
        """A snapshot of the whole machine, restorable with load()."""
        return self._emu.get_state()

    def load(self, snapshot):
        self._emu.set_state(snapshot)

    def close(self):
        """Release the emulator so another can be started in this process."""
        self._emu = None
        self._data = None
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
