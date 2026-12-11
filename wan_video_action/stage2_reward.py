"""Milestone 1 latent event readout and its paired future loss for BWM."""

import torch
from torch import nn
from torch.nn import functional as F

from .stage2_semantic import semantic_weight

OBJECT_SLOTS = (
    "018_microphone", "039_mug", "080_pillbottle", "burger", "fries", "070_paymentsign",
)


class CenterTracker(nn.Module):
    def __init__(self, spatial_shape=(12, 16)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.map = nn.Conv2d(64, 24, 1)
        self.presence = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 6))
        height, width = spatial_shape
        y, x = torch.meshgrid((torch.arange(height) + .5) * (2 / height) - 1,
                              (torch.arange(width) + .5) * (2 / width) - 1, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1).flatten(0, 1))

    def forward(self, x):
        features = self.stem(x)
        maps = self.map(features).reshape(len(features), 8, 3, self.grid.shape[0]).float()
        heat = maps[:, :, 0]
        offsets = maps[:, :, 1:].transpose(2, 3).tanh()
        coords = self.grid + offsets * maps.new_tensor([.25, .333])
        xy = (heat.softmax(-1)[..., None] * coords).sum(2)
        return xy, self.presence(features).float()


class LocalState(nn.Module):
    def __init__(self, features, motion_gate=False):
        super().__init__()
        self.read = nn.Sequential(nn.Linear(2 * features, 96), nn.LayerNorm(96), nn.GELU())
        self.time = nn.ModuleList(
            nn.Sequential(nn.Conv1d(96, 96, 3, padding=d, dilation=d), nn.GroupNorm(8, 96), nn.GELU())
            for d in (1, 2, 4)
        )
        self.out = nn.Linear(96, 5)
        if motion_gate:
            self.motion = nn.Sequential(nn.Linear(1536, 48), nn.LayerNorm(48), nn.GELU())
            self.mtime = nn.ModuleList(
                nn.Sequential(nn.Conv1d(48, 48, 3, padding=d, dilation=d), nn.GroupNorm(6, 48), nn.GELU())
                for d in (1, 2)
            )
            self.mhead = nn.Linear(48, 5)

    def forward(self, x, anchor=None):
        delta = x.diff(dim=1, prepend=x[:, :1])
        features = self.read(torch.cat((x, delta), dim=-1)).transpose(1, 2)
        for layer in self.time:
            features = features + layer(features)
        scores = self.out(features.transpose(1, 2)).sigmoid()
        if anchor is None:
            return scores

        motion = self.motion(torch.cat((x, anchor), dim=-1)).transpose(1, 2)
        for layer in self.mtime:
            motion = motion + layer(motion)
        movement = self.mhead(motion.transpose(1, 2))[..., :1].sigmoid()
        transport = (scores[..., 1:2] * movement).clamp(1e-6, 1 - 1e-6)
        return torch.cat((scores[..., :1], transport, scores[..., 2:]), dim=-1)


class Aperture(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(432, 64),
            nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.spatial(x).squeeze(-1)


def crop_offsets(radius, size):
    axis = torch.linspace(-radius, radius, size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x / 8, y / 6), dim=-1)


class LatentRewardModel(nn.Module):
    """Read the five event types using positions predicted from the input itself."""

    def __init__(self, spatial_shape=(12, 16)):
        super().__init__()
        self.spatial_shape = tuple(spatial_shape)
        self.locator = CenterTracker(self.spatial_shape)
        self.context_xy = LocalState(1538)
        self.motion_gate = LocalState(768, motion_gate=True)
        self.aperture = Aperture()
        self.gt_score_cache = {}
        self.register_buffer("object_offsets", crop_offsets(2.25, 4))
        self.register_buffer("wrist_offsets", crop_offsets(2.15, 7))

    @classmethod
    def from_bundle(cls, path):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle.get("architecture") == "pick_place_five_event_320":
            from .pick_place_event_reward_320 import PickPlaceEventReward
            return PickPlaceEventReward.from_saved_bundle(bundle)
        model = cls(bundle.get("spatial_shape", (12, 16)))
        for name in ("locator", "context_xy", "motion_gate", "aperture"):
            getattr(model, name).load_state_dict(bundle[name])
        return model.eval().requires_grad_(False)

    @staticmethod
    def crop(frames, xy, offsets):
        count, channels = frames.shape[:2]
        slots, size = xy.shape[1], offsets.shape[0]
        grid = (xy[:, :, None, None] + offsets).reshape(count, slots * size, size, 2)
        sampled = F.grid_sample(frames, grid, align_corners=False)
        return sampled.reshape(count, channels, slots, size, size).transpose(1, 2)

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1] != 48 or latents.shape[-2:] != self.spatial_shape:
            raise ValueError(f"Expected [B, 48, T, {self.spatial_shape[0]}, {self.spatial_shape[1]}], got {tuple(latents.shape)}")
        batch, _, time = latents.shape[:3]
        sequence = latents.float().transpose(1, 2)
        frames = sequence.flatten(0, 1)
        temporal_delta = sequence.diff(dim=1, prepend=sequence[:, :1])
        xy, presence = self.locator(torch.cat((sequence, temporal_delta), dim=2).flatten(0, 1))
        num_objects = len(OBJECT_SLOTS)
        object_xy = xy[:, :num_objects]
        local = self.crop(frames, object_xy, self.object_offsets).flatten(2)
        whole = F.adaptive_avg_pool2d(frames, (4, 4)).flatten(1)
        context = torch.cat((local, whole[:, None].expand_as(local), object_xy), dim=-1)

        def object_sequence(features):
            return features.reshape(batch, time, num_objects, -1).transpose(1, 2).flatten(0, 1)

        centers = object_xy.reshape(batch, time, num_objects, 2)
        previous_centers = torch.cat((centers[:, :1], centers[:, :-1]), dim=1)
        current_at_previous = self.crop(
            frames, previous_centers.flatten(0, 1), self.object_offsets,
        ).flatten(2).reshape(batch, time, num_objects, -1)
        local_by_time = local.reshape(batch, time, num_objects, -1)
        previous_local = torch.cat((local_by_time[:, :1], local_by_time[:, :-1]), dim=1)
        anchor = (current_at_previous - previous_local).flatten(0, 1)

        context_scores = self.context_xy(object_sequence(context))
        motion_scores = self.motion_gate(object_sequence(local), object_sequence(anchor))
        scores = torch.stack((
            context_scores[..., 0],
            motion_scores[..., 1],
            context_scores[..., 2],
            context_scores[..., 3],
            motion_scores[..., 4],
        ), dim=-1)
        object_scores = scores.reshape(batch, num_objects, time, -1).transpose(1, 2)
        object_scores = object_scores * presence.sigmoid().reshape(batch, time, num_objects, 1)
        wrist_crops = self.crop(frames, xy[:, num_objects:], self.wrist_offsets)
        aperture = self.aperture(wrist_crops.flatten(0, 1)).sigmoid().reshape(batch, time, 2)
        return torch.cat((object_scores.flatten(2), aperture), dim=-1)


def stage2_reward_loss(pipe, clean_latents, gt_latents, history_t, sigma, *, reward_targets, gt_cache_key=None, event_labels=None):
    """Supervise future event scores on present objects and both grippers."""
    if clean_latents.shape != gt_latents.shape or not 0 <= history_t < clean_latents.shape[2]:
        raise ValueError("Paired reward requires aligned latents and at least one future group")
    model = pipe.stage2_reward
    if next(model.parameters()).device != clean_latents.device:
        model.to(device=clean_latents.device)
        model.gt_score_cache.clear()
    with torch.autocast(device_type=clean_latents.device.type, enabled=False):
        if getattr(pipe, "reward_supervision", "teacher") == "annotation":
            if event_labels is None:
                raise ValueError("Missing simulator event labels for BWM supervision")
            target = event_labels.to(device=clean_latents.device, dtype=torch.float32)
            if target.ndim == 2:
                target = target.unsqueeze(0)
            expected = (clean_latents.shape[0], clean_latents.shape[2], 5*len(OBJECT_SLOTS)+2)
            if target.shape != expected:
                raise ValueError(f"Expected aligned event labels {expected}, got {target.shape}")
        else:
            target = model.gt_score_cache.get(gt_cache_key)
            if target is None:
                with torch.no_grad():
                    target = model(gt_latents)
                # A verified cached VAE window gives the same GT scores on every epoch.
                if gt_cache_key is not None:
                    model.gt_score_cache[gt_cache_key] = target
        prediction = model(clean_latents)[:, history_t:]
        if reward_targets is None:
            raise ValueError("Paired reward loss requires annotated target_ids")
        channels = []
        for name in dict.fromkeys(reward_targets):
            start = 5 * OBJECT_SLOTS.index(name)
            channels.extend(range(start, start + 5))
        aperture_start = 5 * len(OBJECT_SLOTS)
        channels.extend((aperture_start, aperture_start + 1))
        mse = F.mse_loss(prediction[..., channels], target[:, history_t:, channels])
    weight = semantic_weight(pipe.stage2_loss_weight, sigma, pipe.stage2_weight_schedule)
    return mse, weight


def clarity_mismatch_weights(prediction, target, predicted_xy, gt_xy, offsets, spatial_shape, *, return_window_severity=False):
    """Use the maximum wrong-channel error across the two local supports and overlapping objects."""
    valid = prediction.ge(.5).ne(target.ge(.5))
    severity = torch.where(valid, (prediction - target).square(), 0).amax(dim=-1)
    h, w = spatial_shape
    neighbors = offsets.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])

    def footprint(centers):
        centers = torch.nan_to_num(centers, nan=10., posinf=10., neginf=-10.)
        points = (centers[..., None, None, :] + offsets).flatten(-3, -2)
        pixels = (points + 1) * points.new_tensor([w, h]) / 2 - .5
        cells = pixels.floor()[..., None, :] + neighbors
        inside = ((cells >= 0) & (cells < cells.new_tensor([w, h]))).all(-1)
        mass = (1 - (pixels[..., None, :] - cells).abs()).clamp_min(0).prod(-1)
        index = (cells[..., 1] * w + cells[..., 0]).long().clamp(0, h * w - 1)
        accum = mass.new_zeros(*centers.shape[:-1], h * w)
        return accum.scatter_add_(-1, index.flatten(-2), (mass * inside).flatten(-2))

    support = torch.maximum(footprint(predicted_xy), footprint(gt_xy))
    weights = (support * severity[..., None]).amax(dim=-2).unflatten(-1, (h, w))
    if return_window_severity:
        # [B,T,K] -> [B]. Ignore a target with no spatial support in the latent grid.
        window_severity = severity.masked_fill(~support.gt(0).any(dim=-1), 0).amax(dim=(1, 2))
        return weights, valid, window_severity.detach()
    return weights, valid


def stage2_clarity_reward(pipe, clean_latents, gt_latents, history_t, sigma, *, reward_targets, event_labels, clarity_reference=None, return_window_severity=False):
    """Read six per-object scores and use GT annotation for event and clarity supervision."""
    if event_labels is None or not reward_targets:
        raise ValueError("Clarity reward requires event annotations and present object IDs")
    model = pipe.stage2_reward
    device = clean_latents.device
    if next(model.parameters()).device != device:
        model.to(device=device)
        model.gt_score_cache.clear()
    slots = [OBJECT_SLOTS.index(name) for name in dict.fromkeys(reward_targets)]
    target = event_labels.to(device=device, dtype=torch.float32)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    expected = (clean_latents.shape[0], clean_latents.shape[2], 5 * len(OBJECT_SLOTS) + 2)
    if target.shape != expected:
        raise ValueError(f"Expected aligned event labels {expected}, got {target.shape}")
    target = target[:, history_t:]
    with torch.autocast(device_type=device.type, enabled=False):
        events, aperture, clarity, centers = model.clarity_reward_outputs(clean_latents)
        events = events[:, history_t:, slots]
        clarity = clarity[:, history_t:, slots]
        aperture = aperture[:, history_t:]
        event_target = target[..., :-2].unflatten(-1, (len(OBJECT_SLOTS), 5))[:, :, slots]
        # T 的历史前缀已切除。K 为该样本所标注的物体数，每物体五项事件再加一项清晰度。
        # [B,T-history_t,K,6] 展平，拼双侧开度后用 [B,T-history_t,6K+2] 计算 MSE。
        clear_target = torch.ones_like(clarity)
        obj_prediction = torch.cat((events, clarity.unsqueeze(-1)), -1)
        obj_target = torch.cat((event_target, clear_target.unsqueeze(-1)), -1)
        prediction = torch.cat((obj_prediction.flatten(2), aperture), -1)
        full_target = torch.cat((obj_target.flatten(2), target[..., -2:]), -1)
        if clarity_reference is None:
            if getattr(model, "location_in_frame", None) is not None or return_window_severity:
                raise ValueError("Clarity supervision needs grouped GT visibility")
            applicable = torch.ones_like(clarity, dtype=torch.bool)
            offscreen = torch.zeros_like(applicable)
        else:
            ref = clarity_reference.to(device=device).reshape(target.shape[0], -1, len(OBJECT_SLOTS), clarity_reference.shape[-1])[:, history_t:, slots]
            applicable = ref[..., 2].bool()
            offscreen = ref[..., 3].bool() if ref.shape[-1] == 4 else (~applicable & (ref[..., :2].abs()>1).any(-1))
        valid = torch.ones_like(obj_target, dtype=torch.bool)
        valid[..., -1] = applicable
        enabled = torch.cat((valid.flatten(2), torch.ones_like(aperture,dtype=torch.bool)), -1)
        # Offscreen clarity has a fixed 1-vs-1 score: zero residual, one denominator entry.
        reward_mse = ((prediction-full_target).square()*enabled).sum()/(enabled.sum()+offscreen.sum())

        with torch.no_grad():
            gt_centers = model.reward_centers(gt_latents)
            gt_support = gt_centers[:, history_t:, slots]
            if clarity_reference is not None:
                # Use a trustworthy in-frame GT point when the readout abstains on a genuinely visible object.
                gt_support = torch.where((applicable & ~torch.isfinite(gt_support).all(-1))[...,None], ref[...,:2], gt_support)
                gt_support = gt_support.masked_fill((ref[...,:2].abs()>1).any(-1)[...,None],float("nan"))
            mask_result = clarity_mismatch_weights(
                torch.where(valid, obj_prediction.detach(), obj_target), obj_target, centers[:, history_t:, slots].detach(),
                gt_support, model.reader.offset, clean_latents.shape[-2:],
                return_window_severity=return_window_severity,
            )
            spatial_weights, mismatch = mask_result[:2]
            metrics = {
                "clarity_mse": ((clarity.detach()-clear_target).square()*applicable).sum()/(applicable | offscreen).sum().clamp_min(1),
                "clarity_applicable": applicable.float().mean(),
                "reward_mismatch_rate": mismatch.any(-1).float().mean(),
            }
    weight = semantic_weight(pipe.stage2_loss_weight, sigma, pipe.stage2_weight_schedule)
    if return_window_severity:
        metrics["window_severity"] = mask_result[2]
    return reward_mse, weight, spatial_weights, metrics
