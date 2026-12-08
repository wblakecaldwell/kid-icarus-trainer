"""Stage 1-1 as a training environment, for the height-and-death experiment.

The player sees the console's 2 KB of memory (allowed by D-004), chooses one of
a few button combinations every few frames, and is paid for new height and
charged for dying. Every episode starts from a snapshot of the stage start
(D-005). Uses the foundation's emulator and state reader.
"""

import pickle

import gymnasium as gym
import numpy as np

from src import state as states
from src.emulator import Emulator

ACTIONS = [(), ("LEFT",), ("RIGHT",), ("A",), ("LEFT", "A"), ("RIGHT", "A"), ("B",), ("UP", "B")]
START = (((), 400), (("START",), 4), ((), 60), (("START",), 4), ((), 320))
SCREEN = 240


class ClimbEnv(gym.Env):
    def __init__(self, config):
        self.config = config
        self.emulator = Emulator()
        for buttons, frames in START:
            self.emulator.step(buttons, frames)
        self.start = self.emulator.save()
        self.bank = pickle.load(open(config["snapshots"], "rb")) if config.get("snapshots") else []
        size = sum(len(block) for start, block in self.emulator.memory().items() if start < 0x800)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (size,), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def _look(self):
        memory = self.emulator.memory()
        ram = b"".join(block for start, block in memory.items() if start < 0x800)
        return np.frombuffer(ram, np.uint8).astype(np.float32) / 255.0, states.from_memory(memory)

    @staticmethod
    def altitude(reading):
        return reading.height + SCREEN - reading.y

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.bank and self.np_random.random() >= self.config["stage_start_share"]:
            self.emulator.load(self.bank[self.np_random.integers(len(self.bank))])
        else:
            self.emulator.load(self.start)
        observation, self.reading = self._look()
        self.best = self.altitude(self.reading)
        self.first = self.best
        self.steps = self.since_progress = 0
        return observation, {}

    def step(self, action):
        self.emulator.step(ACTIONS[int(action)], self.config["frames_per_step"])
        observation, reading = self._look()
        pay = self.config["reward"]
        reward, died = 0.0, states.died(self.reading, reading)
        self.steps += 1
        self.since_progress += 1
        if died:
            reward += pay["death"]
        elif reading.status == states.PLAYING:
            if self.altitude(reading) > self.best:
                reward += pay["per_pixel_of_new_height"] * (self.altitude(reading) - self.best)
                self.best = self.altitude(reading)
                self.since_progress = 0
            reward += pay["per_health_point_lost"] * max(0, self.reading.health - reading.health)
        self.reading = reading
        truncated = (not died) and (self.steps >= self.config["episode_step_limit"]
                                    or self.since_progress >= self.config["stall_step_limit"])
        info = {}
        if died or truncated:
            info["episode_summary"] = {"climbed": self.best - self.first, "died": died, "steps": self.steps}
        return observation, reward, died, truncated, info

    def close(self):
        self.emulator.close()
