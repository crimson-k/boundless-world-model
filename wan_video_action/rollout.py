import copy
from typing import List

import torch


def _build_autoregressive_history_indices(
    num_generated_frames: int,
    history_frames: int,
) -> List[int]:
    if history_frames <= 0:
        return []
    if num_generated_frames <= 0:
        raise ValueError("Autoregressive history requires at least one generated frame.")
    if num_generated_frames < history_frames:
        return [0] * (history_frames - num_generated_frames) + list(range(num_generated_frames))
    if history_frames == 1:
        return [num_generated_frames - 1]
    return [0] + list(range(num_generated_frames - (history_frames - 1), num_generated_frames))


def _build_autoregressive_action_condition(
    action: torch.Tensor,
    history_indices: List[int],
    future_start: int,
    future_count: int,
    infer_frames: int,
) -> torch.Tensor:
    history_action = action[:, history_indices, :]
    future_action = action[:, future_start : future_start + future_count, :]
    action_condition = torch.cat([history_action, future_action], dim=1)
    current_frames = int(action_condition.shape[1])
    if current_frames < infer_frames:
        pad = action_condition[:, -1:, :].repeat(1, infer_frames - current_frames, 1)
        action_condition = torch.cat([action_condition, pad], dim=1)
    return action_condition



@torch.no_grad()
def rollout_history(pipe, first_frame, actions, target_start, history_frames, window_frames, steps):
    """Roll out from frame zero. Only the target window participates in backward."""
    stride = window_frames - history_frames
    depth = (target_start - 1 + stride - 1) // stride
    iterations = torch.tensor(depth, device=pipe.device)
    if torch.distributed.is_initialized():
        # All FSDP ranks must enter the same number of DiT forwards.
        torch.distributed.all_reduce(iterations, op=torch.distributed.ReduceOp.MAX)
    generated = first_frame.to(device=pipe.device, dtype=pipe.torch_dtype)
    actions = torch.as_tensor(actions, device=pipe.device, dtype=pipe.torch_dtype)
    scheduler = pipe.scheduler
    pipe.scheduler = copy.deepcopy(scheduler)
    try:
        for index in range(int(iterations)):
            active = index < depth
            start = generated.shape[2] if active else 1
            count = min(stride, actions.shape[1] - start) if active else 4
            indices = _build_autoregressive_history_indices(start, history_frames)
            # A short dummy window on finished ranks keeps collectives matched.
            if active:
                action = _build_autoregressive_action_condition(actions, indices, start, count, history_frames + count)
            else:
                action = actions[:, :1].expand(-1, history_frames + count, -1)
            history = generated[:, :, indices]
            video = pipe(input_video=history, action=action,
                         height=history.shape[-2], width=history.shape[-1],
                         num_frames=history_frames + count, num_history_frames=history_frames,
                         num_inference_steps=steps, cfg_scale=1., tiled=False,
                         rand_device="cpu", seed=int(torch.randint(2**31 - 1, ()).item()),
                         output_type="floatpoint", progress_bar_cmd=lambda xs: xs)
            if active:
                keep = min(count, target_start - start)
                generated = torch.cat((generated, video[:, :, history_frames:history_frames + keep]), dim=2)
    finally:
        pipe.scheduler = scheduler
    if generated.shape[2] != target_start:
        raise RuntimeError("Rollout did not reach the target window")
    indices = _build_autoregressive_history_indices(target_start, history_frames)
    return pipe.vae.encode(generated[:, :, indices], device=pipe.device, tiled=False).detach()


def previous_window_indices(target_start, window_frames, history_frames):
    """A full window ending immediately before the target, left-padded at frame zero."""
    if target_start <= 1 or history_frames < 1 or window_frames <= history_frames:
        raise ValueError("A previous window requires a noninitial target and valid lengths")
    start = target_start - (window_frames - history_frames)
    return [0] + [max(0, i) for i in range(start - history_frames + 1, target_start)]


@torch.no_grad()
def one_pass_history(module, shared, sample):
    """Recover the previous GT window at a random training noise level, then use its decoded frames."""
    from .loss import flow_match_forward

    pipe = module.pipe
    start = int(sample["temporal_future_start"])
    active = start > 1
    fallback = shared["precomputed_history_latents"]
    ttl = module.one_pass_reuse_updates if module.training else 0
    if active and ttl:
        key = sample["vae_latent_cache_key"]
        entry = module.history_cache.get(key)
        age = module.history_weight_step - entry[0] if entry is not None else None
        if age is not None and 0 <= age < ttl:
            module.history_stats[0] += 1
            module.history_stats[1] += age
            module.history_stats[2] = max(module.history_stats[2], age)
            fallback = entry[1]
            active = False
        elif age is not None:
            module.history_stats[3] += 1
            module.history_stats[4] += age
            module.history_stats[5] = max(module.history_stats[5], age)
        else:
            module.history_stats[6] += 1
    elif ttl:
        module.history_stats[7] += 1
    any_active = torch.tensor(int(active), device=pipe.device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(any_active, op=torch.distributed.ReduceOp.MAX)
    if not any_active.item():
        return fallback

    previous = dict(shared)
    previous.update(input_video=None, precomputed_latents=None, precomputed_history_latents=None)
    if active:
        source = module.transfer_data_to_device(sample["previous_window"], pipe.device, pipe.torch_dtype)
        anchor = source.pop("anchor")
        previous.update(source)
    else:
        # FSDP ranks must make the same number of calls. Use only the anchor on idle ranks.
        hist = shared["precomputed_history_latents"]
        previous.update(num_frames=module.num_history_frames+4,
                        action=torch.as_tensor(shared["action"], device=pipe.device)[:, :1].expand(-1, module.num_history_frames+4, -1),
                        precomputed_history_latents=hist,
                        precomputed_latents=torch.cat((hist, hist[:, :, -1:]), dim=2))
    inputs = (previous, {}, {})
    for unit in pipe.units:
        inputs = pipe.unit_runner(unit, pipe, *inputs)
    clean = flow_match_forward(pipe, **inputs[0], **inputs[1])["clean_latents"]
    if not active:
        return fallback
    tail = int(getattr(module, "one_pass_tail_groups", 0))
    clean = clean[:, :, -tail:] if tail else clean
    video = pipe.vae.single_decode(clean.to(pipe.torch_dtype), pipe.device)
    keep = min(module.num_history_frames - 1, start - 1)
    frames = torch.cat((anchor.expand(-1, -1, module.num_history_frames - keep, -1, -1),
                        video[:, :, -keep:]), dim=2)
    result = pipe.vae.single_encode(frames, pipe.device).detach()
    if ttl:
        module.history_cache[key] = (module.history_weight_step, result)
    return result
