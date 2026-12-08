"""The network that reads the "map" view (experiments/train_screen/block_map.py).

The pictures went through the library's usual network for pictures, which
is built for pictures of 36 by 36 dots or more; the map is 18 rows by 16
boxes. This one looks at each box with its neighbours (two layers of 3 by 3),
so that what a wall next to him looks like is learned once wherever it is,
and wraps round sideways as the stage does. What it finds goes, with the six
numbers, into 256 values, which the usual small layers that choose the
buttons and judge the moment then read, as for the pictures.

With the enemy list (view.enemies, enemy_list.py, log run 99) a small branch
reads it into 64 values, which join the others before the 256. A copy
trained without it can be widened (train.py): its join keeps its weights
and the new connections start at 0, so it chooses as before until trained.
"""

import gymnasium as gym
import torch
from torch import nn
from torch.nn import functional
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

FEATURES = 256
ENEMY_FEATURES = 64


class WrapConv(nn.Module):
    """A 3 by 3 look at each box and its neighbours; the left and right edges are neighbours, as in the stage."""

    def __init__(self, into, out):
        super().__init__()
        self.conv = nn.Conv2d(into, out, 3)

    def forward(self, x):
        x = functional.pad(x, (1, 1, 0, 0), mode="circular")
        x = functional.pad(x, (0, 0, 1, 1))
        return torch.relu(self.conv(x))


class MapExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict):
        super().__init__(observation_space, FEATURES)
        layers, rows, columns = observation_space["map"].shape
        numbers = observation_space["numbers"].shape[0]
        self.look = nn.Sequential(WrapConv(layers, 32), WrapConv(32, 64), nn.Flatten(),
                                  nn.Linear(64 * rows * columns, FEATURES), nn.ReLU())
        self.enemies = None
        extra = 0
        if "enemies" in observation_space.spaces:
            self.enemies = nn.Sequential(nn.Linear(observation_space["enemies"].shape[0], ENEMY_FEATURES), nn.ReLU())
            extra = ENEMY_FEATURES
        self.join = nn.Sequential(nn.Linear(FEATURES + numbers + extra, FEATURES), nn.ReLU())

    def forward(self, observations):
        seen = self.look(observations["map"].float())
        parts = [seen, observations["numbers"].float()]
        if self.enemies is not None:
            parts.append(self.enemies(observations["enemies"].float()))
        return self.join(torch.cat(parts, dim=1))
