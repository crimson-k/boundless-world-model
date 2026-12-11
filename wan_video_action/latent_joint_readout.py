
"""Read two arms' joint landmarks from Wan clean latents without decoding."""
import torch
from torch import nn
from torch.nn import functional as F

JOINT_NAMES = tuple(f"{side}{j}" for side in ("L", "R") for j in range(1, 9))
AXIS_NAMES = tuple(f"{side}{j}_direction" for side in ("L", "R") for j in range(1, 7))
LANDMARKS = JOINT_NAMES + AXIS_NAMES


class LatentJointReadout(nn.Module):
    def __init__(self, channels=80, temporal_context=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(48, channels, 3, padding=1),
                                  nn.GroupNorm(8, channels), nn.GELU())
        self.temporal = nn.Conv3d(channels, channels, (3, 1, 1), groups=channels) if temporal_context else None
        self.spatial = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                                     nn.GroupNorm(8, channels), nn.GELU())
        width = 4 * len(LANDMARKS)
        self.heatmaps = nn.Conv2d(channels, width, 1)
        self.in_frame = nn.Linear(channels, width)
        self.register_buffer("mean", torch.zeros(1, 48, 1, 1, 1))
        self.register_buffer("std", torch.ones(1, 48, 1, 1, 1))
        yy, xx = torch.meshgrid(torch.linspace(0, 239, 15), torch.linspace(0, 319, 20), indexing="ij")
        self.register_buffer("pixel_grid", torch.stack((xx.flatten(), yy.flatten()), -1))

    def forward(self, latent):
        # [B,48,T,15,20] -> [B,T,4,28,2]. The first latent group has only one source frame.
        batch, _, time, height, width = latent.shape
        signal = ((latent.float() - self.mean) / self.std).transpose(1, 2)
        spatial = self.stem(signal.reshape(batch * time, 48, height, width))
        if self.temporal is not None:
            context = spatial.reshape(batch, time, -1, height, width).transpose(1, 2)
            context = self.temporal(F.pad(context, (0, 0, 0, 0, 2, 0)))
            spatial = spatial + context.transpose(1, 2).reshape_as(spatial)
        features = self.spatial(spatial)
        heat = self.heatmaps(features).float().reshape(batch, time, 4, len(LANDMARKS), height * width)
        presence = self.in_frame(features.mean((-1, -2))).float().reshape(batch, time, 4, len(LANDMARKS))
        presence = presence + heat.amax(-1)
        xy = heat.softmax(-1) @ self.pixel_grid
        return xy, presence, heat
