"""Spatial guidance for the fixed RoboTwin 320×240 D435 head camera."""
import numpy as np
import torch


def project_grippers(action):
    """Raw eef_abs [F,14] -> left/right pixel coordinates [F,4]."""
    xyz = action[:, [0, 1, 2, 7, 8, 9]].reshape(-1, 2, 3)
    x, y, z = np.moveaxis(xyz, -1, 0)
    # OpenCV world-to-camera calibration from observation/head_camera in the archive.
    depth = .6 * y - .8 * z + 1.35
    safe_depth = np.where(depth > 0, depth, 1)
    u = 160 + 358.6421814 * (x + .032) / safe_depth
    v = 120 + 358.6421814 * (-.8 * y - .6 * z + .45) / safe_depth
    visible = (depth > 0) & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < 320) & (v >= 0) & (v < 240)
    return np.where(visible[..., None], np.stack((u, v), axis=-1), -1024).reshape(-1, 4)


def gripper_heatmaps(pixels, grid_h, grid_w, stride_h, stride_w):
    """[B,F,4] -> [B,T,H,W,8], one map per arm per frame in each VAE group."""
    pixels = torch.cat((pixels[:, :1].expand(-1, 3, -1), pixels), dim=1)
    pixels = pixels.reshape(pixels.shape[0], -1, 8, 2).float()
    u, v = pixels.unbind(-1)
    x = (torch.arange(grid_w, device=pixels.device) + .5) * stride_w
    y = (torch.arange(grid_h, device=pixels.device) + .5) * stride_h
    dx = ((u[..., None] - x) / stride_w).square()
    dy = ((v[..., None] - y) / stride_h).square()
    heat = (-.5 * (dy[..., :, None] + dx[..., None, :])).exp()
    return (heat * (u >= 0)[..., None, None]).permute(0, 1, 3, 4, 2)
