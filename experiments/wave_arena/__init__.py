"""Wave Arena: single-screen non-scrolling horizontal-wrap combat training gym for NES Kid Icarus."""

from experiments.wave_arena.arena import WaveArena
from experiments.wave_arena.env import WaveArenaEnv
from experiments.wave_arena.waves import WAVES, WaveSpec

__all__ = ["WaveArena", "WaveArenaEnv", "WAVES", "WaveSpec"]
