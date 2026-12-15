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


class WrapConvStride(nn.Module):
    """Horizontally circular-padded (or zero-padded when non-wrapping) 3x3 conv with configurable stride."""

    def __init__(self, into, out, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(into, out, 3, stride=stride)

    def forward(self, x, wraps=None):
        if wraps is None:
            x = functional.pad(x, (1, 1, 0, 0), mode="circular")
            x = functional.pad(x, (0, 0, 1, 1))
            return self.conv(x)
        if bool(wraps.all()):
            x = functional.pad(x, (1, 1, 0, 0), mode="circular")
            x = functional.pad(x, (0, 0, 1, 1))
            return self.conv(x)
        if bool((~wraps).all()):
            x = functional.pad(x, (1, 1, 1, 1))
            return self.conv(x)
        x_circ = functional.pad(functional.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
        x_zero = functional.pad(x, (1, 1, 1, 1))
        x_pad = torch.where(wraps.view(-1, 1, 1, 1), x_circ, x_zero)
        return self.conv(x_pad)


class ResWrapBlock(nn.Module):
    """Compact wrap-aware residual block preserving spatial dimensions."""

    def __init__(self, channels):
        super().__init__()
        self.c1 = WrapConvStride(channels, channels, stride=1)
        self.c2 = WrapConvStride(channels, channels, stride=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x, wraps=None):
        h = functional.relu(self.norm1(self.c1(x, wraps=wraps)))
        h = self.norm2(self.c2(h, wraps=wraps))
        return functional.relu(x + h)


class MapExtractorV2(BaseFeaturesExtractor):
    """Compact (~350K-param) residual wrap-conv + permutation-invariant DeepSets entity encoder for obs_version 2..5.

    Replaces the 4.7M-param flat FC bottleneck in MapExtractor with strided residual convolutions
    (full-map receptive field) and shared per-entity embeddings with masked max/mean pooling.
    For obs_version >= 5 (numbers dim >= 21), automatically switches between circular and zero horizontal
    padding per sample using numbers[:, 20] (wraps_horizontally).
    """

    def __init__(self, observation_space: gym.spaces.Dict):
        super().__init__(observation_space, FEATURES)
        layers, rows, columns = observation_space["map"].shape
        numbers_dim = observation_space["numbers"].shape[0]
        entity_dim = observation_space["entities"].shape[-1]

        # 18x16 -> 18x16 -> 9x8 -> 5x4 (64 * 20 = 1280 features, vs 18,432 in v1)
        self.map_net = nn.Sequential(
            WrapConvStride(layers, 32, stride=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            ResWrapBlock(32),
            WrapConvStride(32, 64, stride=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            ResWrapBlock(64),
            WrapConvStride(64, 64, stride=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, layers, rows, columns)
            flat_dim = self.map_net(dummy).shape[1]
        self.map_proj = nn.Sequential(nn.Linear(flat_dim, 192), nn.LayerNorm(192), nn.ReLU())

        # Permutation-invariant per-entity shared MLP (DeepSets) -> masked max + mean pool (96 dims)
        self.entity_mlp = nn.Sequential(
            nn.Linear(entity_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 48),
            nn.ReLU(),
        )
        self.num_proj = nn.Sequential(nn.Linear(numbers_dim, 32), nn.ReLU())
        self.join = nn.Sequential(nn.Linear(192 + 96 + 32, FEATURES), nn.LayerNorm(FEATURES), nn.ReLU())

    def forward(self, observations):
        nums = observations["numbers"].float()
        wraps = (nums[:, 20] >= 0.0) if nums.shape[1] >= 21 else None
        h = observations["map"].float()
        if wraps is None:
            h = self.map_net(h)
        else:
            for layer in self.map_net:
                if isinstance(layer, (WrapConvStride, ResWrapBlock)):
                    h = layer(h, wraps=wraps)
                else:
                    h = layer(h)
        map_feat = self.map_proj(h)
        num_feat = self.num_proj(nums)

        ent = observations["entities"].float()          # (B, N, entity_dim)
        mask = (ent[:, :, 0:1] > 0.5).float()           # (B, N, 1)
        emb = self.entity_mlp(ent) * mask               # (B, N, 48)
        count = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = emb.sum(dim=1) / count
        # Masked max pool (zero when no entities are present)
        has_any = (mask.sum(dim=1) > 0.5).float()
        masked_for_max = emb + (1.0 - mask) * (-1e4)
        max_pool = masked_for_max.max(dim=1).values * has_any
        ent_feat = torch.cat([max_pool, mean_pool], dim=1)

        return self.join(torch.cat([map_feat, ent_feat, num_feat], dim=1))
