"""Forecast the next four-frame events from Wan history latents and action commands."""
import torch
from torch import nn
from torch.nn import functional as F

from .stage2_reward import OBJECT_SLOTS

OBJECT_EVENTS = ("lift", "transport", "attached_left", "attached_right", "object_stability")


class FutureEventPredictor(nn.Module):
    """Read anchor and past only. Action tokens cover anchor, eight past, four commanded frames."""

    def __init__(self, use_vision=True, width=96):
        super().__init__()
        self.use_vision = use_vision
        self.action = nn.Sequential(nn.Linear(13 * 28, 2 * width), nn.LayerNorm(2 * width),
                                    nn.GELU(), nn.Linear(2 * width, width))
        self.queries = nn.Parameter(torch.randn(len(OBJECT_SLOTS) + 2, width) * .03)
        if use_vision:
            self.image = nn.Sequential(nn.Conv2d(48, 64, 3, padding=1), nn.GroupNorm(8, 64),
                                       nn.GELU(), nn.Conv2d(64, width, 3, stride=2, padding=1))
            self.xy = nn.Linear(2, width)
            self.time = nn.Parameter(torch.randn(3, width) * .02)
            self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
            self.visual_norm = nn.LayerNorm(width)
        self.query_norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.objects = nn.Linear(width, len(OBJECT_EVENTS))
        self.grippers = nn.Linear(width, 1)
        self.presence = nn.Linear(width, 1)

    def forward(self, history, actions):
        """History [B,48,3,15,20], normalized actions [B,13,14]; returns logits."""
        delta = actions.diff(dim=1, prepend=actions[:, :1])
        act = self.action(torch.cat((actions, delta), dim=-1).flatten(1))
        query = self.queries[None] + act[:, None]
        if self.use_vision:
            batch, channels, time, height, width = history.shape
            features = self.image(history.transpose(1, 2).reshape(batch * time, channels, height, width))
            h, w = features.shape[-2:]
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=history.device),
                                    torch.linspace(-1, 1, w, device=history.device), indexing="ij")
            xy = self.xy(torch.stack((xx, yy), dim=-1).flatten(0, 1))
            tokens = features.flatten(2).transpose(1, 2).reshape(batch, time, h * w, -1)
            tokens = self.visual_norm((tokens + xy[None, None] + self.time[None, :, None]).flatten(1, 2))
            query = query + self.attend(query, tokens, tokens, need_weights=False)[0]
        query = self.query_norm(query + self.mix(query))
        objects, grippers = query[:, :-2], query[:, -2:]
        return self.objects(objects), self.grippers(grippers).squeeze(-1), self.presence(objects).squeeze(-1)

    @torch.no_grad()
    def predict(self, history, actions):
        """Return conditional object events, left/right aperture and object presence probabilities."""
        dtype = self.action[0].weight.dtype
        device = self.action[0].weight.device
        history = history.to(device=device, dtype=dtype) if self.use_vision else None
        actions = actions.to(device=device, dtype=dtype)
        return tuple(x.sigmoid() for x in self(history, actions))

    @classmethod
    def from_bundle(cls, path):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(use_vision=bundle["use_vision"])
        model.load_state_dict(bundle["model"])
        return model.eval()
