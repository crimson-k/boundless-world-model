"""Frozen appearance heads fitted on grouped training-rollout features."""

import math

import torch
from torch import nn

from .stage2_reward import OBJECT_SLOTS, LatentRewardModel


def appearance_features(latents, reader, *, encoded=None, projected=None):
    # latents: [B,48,T,15,20]。共享定位 logits [B,T,8,300]，清晰度只读前六个物体中心 [B,T,6,2]。
    # 修改特征维度或估计器输入时，同步更新本文件的维度注释与方案书的 VolumeReader 图。
    frames = latents.transpose(1, 2).float()
    batch, time = frames.shape[:2]
    volume, logits = reader.encode_volume(latents) if encoded is None else encoded
    heat = logits.float().softmax(-1)
    coords = heat @ reader.grid
    centers = coords[:, :, :6]
    offsets = reader.offset
    axis = torch.linspace(-.34, .34, 7, device=latents.device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    expanded = torch.stack((xx * .75, yy), -1)

    def crops(stream, grid):
        # [B,T,C,15,20] → [B,T,6,C,S,S]。原 latent 的 C=48，ROI 投影的 C=24，S 取 4 或 7。
        region = LatentRewardModel.crop(stream.flatten(0, 1), centers.flatten(0, 1), grid)
        return region.reshape(batch, time, 6, *region.shape[2:])

    def stats(region):
        # 每通道五个空间统计量，输出 [B,T,6,5C]，即原 latent 的 240 维或 ROI 投影的 120 维。
        return torch.cat((
            region.mean(dim=(-2,-1)),
            region.std(dim=(-2,-1),unbiased=False),
            region.abs().amax(dim=(-2,-1)),
            region.diff(dim=-1).abs().mean(dim=(-2,-1)),
            region.diff(dim=-2).abs().mean(dim=(-2,-1)),
        ), dim=-1)

    raw = crops(frames, offsets)
    fine = crops(frames, expanded)
    roi_volume = (reader.roi(volume) if projected is None else projected).transpose(1, 2)
    projected = crops(roi_volume, expanded)
    spread = (reader.grid - centers[...,None,:]).square().mul(heat[:,:,:6,:,None]).sum(dim=(-2,-1))
    attention = heat[:, :, :6]
    d_wrist = torch.cdist(centers, coords[:, :, 6:]).amin(-1)
    location = torch.stack((
        spread, attention.amax(-1), -(attention*attention.clamp_min(1e-8).log()).sum(-1),
        d_wrist, centers[...,0].abs(), centers[...,1].abs(),
    ), dim=-1)
    fine_stats = stats(fine)
    projected_stats = stats(projected)
    temporal_delta = fine_stats - fine_stats.median(dim=1,keepdim=True).values
    # 在原软中心之外，再用 softmax(4×logits) 的加权中心和 argmax 网格中心取样。
    sharp_attention = (logits[:, :, :6] * 4).softmax(-1)
    sharp_centers = sharp_attention @ reader.grid
    peak_centers = reader.grid[logits[:, :, :6].argmax(-1)]
    soft_centers = centers
    centers = sharp_centers
    sharp = crops(frames, expanded)
    sharp_projected = crops(roi_volume, offsets)
    centers = peak_centers
    peak = crops(frames, offsets)
    uncertainty = torch.stack((
        (peak_centers - soft_centers).norm(dim=-1),
        (sharp_centers - soft_centers).norm(dim=-1),
        sharp_attention.amax(-1),
        logits[:, :, :6].amax(-1),
        logits[:, :, :6].std(-1, unbiased=False),
    ), dim=-1)
    # 各特征共用 [B,T,6] 前缀。按返回顺序末维分别为 768、240、120、6、240、240、120、240、5。
    # 清晰度分类时另接 6 维物体 one-hot，当前 bundle 按 view 选取其中若干特征块。
    return (
        raw.flatten(3),
        fine_stats,
        projected_stats,
        location,
        temporal_delta,
        stats(sharp),
        stats(sharp_projected),
        stats(peak),
        uncertainty,
    )


class AppearanceEstimate(nn.Module):
    def __init__(self, spec, family):
        super().__init__()
        self.family = family
        self.view = spec["view"]
        self.register_buffer("mean", torch.cat([mu for mu,_ in spec["stats"]]))
        scales = [std * math.sqrt(len(mu) * len(self.view)) for mu,std in spec["stats"]]
        self.register_buffer("std", torch.cat(scales))
        self.register_buffer("raw_std", torch.cat([std for _,std in spec["stats"]]))
        if family == "kernel":
            self.kind = spec["kind"]
            self.threshold = spec["threshold"]
            self.register_buffer("prototypes", spec["prototype"])
            self.register_buffer("coeff", spec["coeff"])
        else:
            self.nets = nn.ModuleList()
            for state in spec["nets"]:
                net = nn.Sequential(
                    nn.Linear(len(self.mean), spec["hidden"]), nn.GELU(),
                    nn.Dropout(0.0), nn.Linear(spec["hidden"], 1),
                )
                net.load_state_dict(state)
                self.nets.append(net)

    def forward(self, features):
        # 当前单一清晰度头的五套核估计器输入维度依次为 372、492、611、492、126，各用 175 个原型。
        # 维度从 bundle 的 view 与 stats 决定，单个估计器输出 [B*T*6]。
        z = torch.cat([features[i] for i in self.view], dim=-1)
        z = ((z - self.mean) / self.raw_std).clamp(-5, 5) * (self.raw_std / self.std)
        if self.family == "mlp":
            return torch.stack([net(z).squeeze(-1) for net in self.nets]).mean(0)
        if self.kind == 0:
            kernel = z @ self.prototypes.T + 1
        elif self.kind == 1:
            kernel = (z @ self.prototypes.T + 1).square()
        else:
            kernel = torch.exp(-torch.cdist(z, self.prototypes).square() * self.kind)
        return kernel @ self.coeff - self.threshold


class AppearanceReadout(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.calibration = bundle.get("calibration", {"scale": 1., "bias": 0.})
        objects = bundle["objects"]
        self.register_buffer("object_order", torch.eye(6)[[objects.index(s) for s in OBJECT_SLOTS]])
        self.heads = nn.ModuleList()
        self.shifts = []
        for attr in bundle["heads"]:
            self.shifts.append(attr["shift"])
            specs = attr["models"] if attr["family"] == "kernel" else [attr]
            self.heads.append(nn.ModuleList([AppearanceEstimate(s,attr["family"]) for s in specs]))

    def classify_features(self, features):
        values = []
        for estimators, shift in zip(self.heads, self.shifts):
            score = torch.stack([estimate(features) for estimate in estimators]).mean(0) - shift
            values.append(score)
        return torch.stack(values, dim=-1) * self.calibration["scale"] + self.calibration["bias"]

    def forward(self, latents, reader, *, encoded=None, projected=None):
        features = appearance_features(latents, reader, encoded=encoded, projected=projected)
        # [B,T,6] 展平为 B*T*6 个样本。当前头集成后再还原为 [B,T,6,1] logits。
        shape = features[0].shape[:3]
        one_hot = self.object_order.reshape(1,1,6,6).expand(*shape,6)
        flattened = [value.flatten(0,2) for value in (*features,one_hot)]
        return self.classify_features(flattened).reshape(*shape,len(self.heads))
