
"""Frozen SAM3 finger segmentation for projected-gripper supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class GripperSilhouette(nn.Module):
    def __init__(self, sam_path, decoder_path, device, image_size=1008, frame_batch=4):
        super().__init__()
        from safetensors.torch import load_file
        from transformers import Sam3Model

        sam = Sam3Model.from_pretrained(sam_path, local_files_only=True, dtype=torch.bfloat16)
        self.encoder = sam.vision_encoder
        decoder = sam.mask_decoder
        self.head = nn.ModuleDict({
            "pixel_decoder": decoder.pixel_decoder,
            "semantic_projection": decoder.semantic_projection,
            "finger_projection": nn.Conv2d(decoder.pixel_decoder.out_channels, 1, 1),
        })
        state = load_file(decoder_path)
        if "boundary_refiner.0.weight" in state:
            self.head["boundary_refiner"] = nn.Sequential(
                nn.Conv2d(5, 24, 3, padding=1), nn.GELU(),
                nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.GELU(),
                nn.Conv2d(24, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 2, 1),
            )
        self.head.load_state_dict(state)
        self.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.frame_batch = frame_batch
        self.set_image_size(image_size)

    def set_image_size(self, image_size):
        from transformers.models.sam3.modeling_sam3 import Sam3ViTRotaryEmbedding

        backbone = self.encoder.backbone
        config = backbone.config
        if image_size % (config.patch_size * config.window_size):
            raise ValueError("SAM3 image size must cover full local attention windows")
        self.image_size = image_size
        # The checkpoint already supports tiled absolute positions. Match the rotary grid to this input.
        grid = image_size // config.patch_size
        weight = next(backbone.parameters())
        for layer in backbone.layers:
            if layer.window_size == 0:
                layer.rotary_emb = Sam3ViTRotaryEmbedding(
                    config, grid, grid, config.window_size / grid
                ).to(device=weight.device, dtype=weight.dtype)

    def forward(self, rgb):
        # rgb [B, 3, 240, 320] already uses the SAM3 normalization [-1, 1].
        pixels = F.interpolate(rgb.float(), size=(self.image_size, self.image_size), mode="bilinear",
                               align_corners=False, antialias=True).bfloat16()
        pyramid = self.encoder(pixels).fpn_hidden_states[:-1]
        resized = [F.interpolate(f, (n, n), mode="bilinear", align_corners=False)
                   for f, n in zip(pyramid, (144, 72, 36))]
        feature = self.head["pixel_decoder"](resized)
        logits = torch.cat([self.head[key](feature)
                            for key in ("semantic_projection", "finger_projection")], dim=1)
        logits = F.interpolate(logits.float(), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        if "boundary_refiner" in self.head:
            value = torch.cat((rgb.float(), logits.clamp(-8, 8) / 4), dim=1).bfloat16()
            logits = logits + self.head["boundary_refiner"](value).float()
        return logits[:, 1]



def decode_future(vae, latents, history_groups, chunk_groups):
    """Decode the future once, retaining the causal dependency across all future chunks."""
    from diffsynth.models.wan_video_vae import CausalConv3d, unpatchify

    model = vae.model
    scale_mean, scale_inv_std = (v.to(latents).view(1, -1, 1, 1, 1) for v in vae.scale)
    scaled = latents / scale_inv_std + scale_mean
    state = [None for child in model.decoder.modules() if isinstance(child, CausalConv3d)]

    def block(features, cache, first_group=False):
        cache = list(cache)
        frames = []
        if first_group:
            frame, cache, _ = model.decoder(features[:, :, :1], feat_cache=cache,
                                             feat_idx=[0], first_chunk=True)
            frames.append(frame)
            features = features[:, :, 1:]
        if features.shape[2]:
            frame, cache, _ = model.decoder(features, feat_cache=cache, feat_idx=[0])
            frames.append(frame)
        return torch.cat(frames, dim=2), tuple(cache)

    if history_groups:
        with torch.no_grad():
            history = model.conv2(scaled[:, :, :history_groups])
            _, state = block(history, state, first_group=True)
    future = model.conv2(scaled[:, :, history_groups:])
    decoded = []
    for offset, part in enumerate(future.split(chunk_groups, dim=2)):
        start = history_groups == 0 and offset == 0
        if torch.is_grad_enabled() and part.requires_grad:
            rgb, state = checkpoint(block, part, state, start, use_reentrant=False, preserve_rng_state=False)
        else:
            rgb, state = block(part, state, start)
        decoded.append(unpatchify(rgb, patch_size=2))
    return torch.cat(decoded, dim=2).clamp(-1, 1)


def silhouette_per_frame(logits, target):
    positive = target.sum(dim=(-2, -1))
    negative = (1 - target).sum(dim=(-2, -1))
    false_negative = (F.softplus(-logits) * target).sum(dim=(-2, -1)) / positive.clamp_min(1)
    false_positive = (F.softplus(logits) * (1 - target)).sum(dim=(-2, -1)) / negative.clamp_min(1)
    bce = (false_negative + false_positive) / (1 + (positive > 0).float())
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * target).sum(dim=(-2, -1)) + 1) / (prob.sum(dim=(-2, -1)) + positive + 1)
    return bce + dice


def gripper_geometry_loss(pipe, clean_latents, history_groups, target):
    frames = decode_future(pipe.vae, clean_latents.to(pipe.torch_dtype), history_groups,
                           pipe.gripper_vae_chunk_groups)
    # [B,3,72,240,320] -> [B*72,3,240,320]. Each image receives its own silhouette loss.
    images = frames.transpose(1, 2).flatten(0, 1)
    target = target.to(device=images.device, dtype=torch.float32).reshape(-1, *images.shape[-2:])
    if len(images) != len(target):
        raise ValueError(f"Decoded {len(images)} future frames for {len(target)} geometry targets")

    reader = pipe.gripper_silhouette
    total = images.new_zeros((), dtype=torch.float32)
    for rgb, mask in zip(images.split(reader.frame_batch), target.split(reader.frame_batch)):
        if rgb.requires_grad:
            # Compute each frozen SAM3 batch's RGB gradient once. Its activations can be freed
            # before the next batch, while the VAE/DiT still receives the exact chain-rule gradient.
            sam_rgb = rgb.detach().requires_grad_(True)
            loss = silhouette_per_frame(reader(sam_rgb), mask).sum() / len(images)
            rgb_grad, = torch.autograd.grad(loss, sam_rgb)
            total = total + loss.detach() + ((rgb.float() - sam_rgb.detach().float()) * rgb_grad.float()).sum()
        else:
            total = total + silhouette_per_frame(reader(rgb), mask).sum() / len(images)
    return total
