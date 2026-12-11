"""Joint projection targets and frozen clean-latent supervision for BWM."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .latent_joint_readout import JOINT_NAMES, LANDMARKS, LatentJointReadout


def load_joint_readout(path, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["model_kwargs"]["temporal_context"] or tuple(saved["landmarks"]) != LANDMARKS:
        raise ValueError("Joint supervision requires the static 28-landmark readout")
    reader = LatentJointReadout(**saved["model_kwargs"])
    reader.load_state_dict(saved["state_dict"])
    return reader.to(device).eval().requires_grad_(False)


@lru_cache(maxsize=64)
def read_joint_targets(root, task, episode):
    with np.load(Path(root) / f"{task}__{episode}.npz", allow_pickle=False) as record:
        return {key: record[key] for key in ("xy", "visible", "usable")}


def select_joint_targets(root, task, episode, frame_indices):
    index = np.asarray(frame_indices, dtype=np.int64)
    return {key: torch.from_numpy(value[index]) for key, value in
            read_joint_targets(root, task, int(episode)).items()}


def joint_point_loss(reader, future_latents, targets):
    # [B,48,T,15,20] -> [B,T*4,16,2] and [B,T*4,16]; history is already removed.
    count = len(JOINT_NAMES)
    frames = future_latents.shape[2] * 4
    with torch.autocast(device_type=future_latents.device.type, dtype=torch.bfloat16,
                        enabled=future_latents.is_cuda):
        coordinates, visibility, _ = reader(future_latents)
    location = coordinates.flatten(1, 2)[:, :, :count]
    logits = visibility.flatten(1, 2)[:, :, :count]
    reference = targets["xy"].to(location).reshape(-1, frames, count, 2)
    visible = targets["visible"].to(device=location.device).reshape(-1, frames, count)
    usable = targets["usable"].to(device=location.device).reshape_as(visible)
    valid = visible & usable
    coordinate_error = F.smooth_l1_loss(location, reference, reduction="none", beta=8).sum(-1) / 16
    visibility_error = F.binary_cross_entropy_with_logits(logits, visible.float(), reduction="none")
    coordinate_loss = (coordinate_error * valid).sum() / valid.sum().clamp_min(1)
    visibility_loss = (visibility_error * usable).sum() / usable.sum().clamp_min(1)
    return coordinate_loss, visibility_loss


def guidance_reader(args, device):
    if not args.joint_guidance_strength:
        return None
    if args.joint_guidance_strength < 0 or not 0 <= args.joint_guidance_start < args.num_inference_steps:
        raise ValueError("Invalid joint guidance strength or starting denoising round")
    if not (args.joint_readout_path and args.joint_target_root) or (args.width, args.height) != (320, 240):
        raise ValueError("Joint guidance needs the frozen readout and projected targets at 320x240")
    return load_joint_readout(args.joint_readout_path, device)


def guide_joint_step(reader, targets, sample, step, velocity, sigma, history_t, strength):
    # Differentiate through the static readout at the estimated clean latent.
    # Keep velocity fixed to avoid a DiT backward pass during inference.
    current = sample[:, :, history_t:]
    denoised = current.float() - sigma * velocity[:, :, history_t:].float()
    with torch.enable_grad():
        denoised.requires_grad_()
        coordinate, visibility = joint_point_loss(reader, denoised, targets)
        gradient, = torch.autograd.grad(coordinate + visibility, denoised)
    next_future = step[:, :, history_t:]
    dims = (1, 3, 4)
    flow_rms = (next_future.float() - current.float()).square().mean(dims, keepdim=True).sqrt()
    grad_rms = gradient.square().mean(dims, keepdim=True).sqrt()
    correction = strength * flow_rms * gradient / grad_rms.clamp_min(1e-8)
    step[:, :, history_t:] = (next_future.float() - correction).to(step.dtype)
    return step
