import torch

from .stage2_reward import stage2_clarity_reward, stage2_reward_loss
from .stage2_semantic import stage2_prior_loss


def mix_weighted_flow(error, mask, local_weight, timestep_weight):
    if mask.shape != error.shape:
        raise ValueError(f"Local flow mask shape {mask.shape} differs from flow error {error.shape}")
    axes = (1, 2, 3)
    global_mse = error.mean(dim=axes)
    count = mask.sum(dim=axes)
    local_mse = (error * mask).sum(dim=axes) / count.clamp_min(torch.finfo(error.dtype).tiny)
    local_mse = torch.where(count > 0, local_mse, global_mse)
    loss = ((1 - local_weight) * global_mse + local_weight * local_mse).mean() * timestep_weight
    return loss, {
        "flow_global": global_mse.mean().detach() * timestep_weight,
        "flow_local": local_mse.mean().detach() * timestep_weight,
        "local_flow_coverage": (mask > 0).float().mean().detach(),
        "local_flow_active": (count > 0).float().mean().detach(),
    }


def flow_match_forward(pipe, *, timestep_id=None, defer_local_flow=False, **inputs):
    """Return the flow loss and clean latents estimated from the final velocity."""
    local_flow_mask = inputs.pop("local_flow_mask", None)
    if "lora" in inputs:
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    if timestep_id is None:
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    else:
        timestep_id = torch.as_tensor(timestep_id, dtype=torch.long).reshape(1)
    # Keep the rounded value on the scheduler's device as well as on the DiT's.
    # The scheduler can then use it without copying the scalar back from CUDA.
    scheduler_timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype)
    timestep = scheduler_timestep.to(device=pipe.device, non_blocking=True)

    input_latents = inputs["input_latents"]
    noise = inputs["noise"]

    inputs["latents"] = pipe.scheduler.add_noise(input_latents, noise, scheduler_timestep)  # (1 - sigma) * z₀ + sigma * ε
    training_target = pipe.scheduler.training_target(input_latents, noise, timestep)  # ε - z₀

    history_t = int(inputs.get("fused_condition_latent_frames") or 0)
    history_condition_latents = inputs.get("history_condition_latents")
    if history_t > 0:
        inputs["latents"][:, :, :history_t] = history_condition_latents[:, :, :history_t]

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}

    velocity_pred = pipe.model_fn(
        **models,
        **inputs,
        timestep=timestep,
    )
    if velocity_pred.shape != input_latents.shape:
        raise ValueError(
            f"Final DiT velocity must match GT VAE latents, got {tuple(velocity_pred.shape)} "
            f"and {tuple(input_latents.shape)}"
        )
    # add_noise 按实际传入的 timestep 查最近项；BF16 舍入后不一定仍是原抽样索引。
    noise_timestep_id = (pipe.scheduler.timesteps - scheduler_timestep).abs().argmin()
    sigma = pipe.scheduler.sigmas[noise_timestep_id].to(device=pipe.device, dtype=torch.float32).reshape(1)
    clean_latents = inputs["latents"].float() - sigma.reshape(-1, 1, 1, 1, 1) * velocity_pred.float()
    if history_t > 0:
        clean_latents = torch.cat(
            [history_condition_latents[:, :, :history_t].float(), clean_latents[:, :, history_t:]],
            dim=2,
        )

    flow_start = history_t if pipe.action_injection_mode == "adaln" else 0
    velocity_pred = velocity_pred[:, :, flow_start:]
    training_target = training_target[:, :, flow_start:]
    timestep_weight = pipe.scheduler.training_weight(scheduler_timestep)
    flow_metrics = {}
    local_weight = getattr(pipe, "local_flow_weight", 0.0)
    if defer_local_flow:
        error = (velocity_pred.float() - training_target.float()).square().mean(dim=1)
        flow_loss = error.mean() * timestep_weight
    elif local_weight:
        if local_flow_mask is None:
            raise ValueError("Local flow loss requires the GT interaction mask")
        mask = local_flow_mask.to(device=velocity_pred.device, dtype=torch.bool)
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        error = (velocity_pred.float() - training_target.float()).square().mean(dim=1)
        flow_loss, flow_metrics = mix_weighted_flow(error, mask[:, flow_start:], local_weight, timestep_weight)
    else:
        flow_loss = torch.nn.functional.mse_loss(velocity_pred.float(), training_target.float()) * timestep_weight

    return {
        "flow_timestep_weight": timestep_weight,
        "flow_loss": flow_loss,
        "flow_metrics": flow_metrics,
        "deferred_flow": (error, timestep_weight, flow_start) if defer_local_flow else None,
        "clean_latents": clean_latents,
        "velocity_pred": velocity_pred,
        "input_latents": input_latents,
        "history_t": history_t,
        "timestep_id": timestep_id,
        "sigma": sigma,
    }


def FlowMatchSFTLossWanAction(pipe, **inputs):
    joint_targets = inputs.pop("joint_targets", None)
    gripper_target = inputs.pop("gripper_mask", None)
    stage2_enabled = float(getattr(pipe, "stage2_loss_weight", 0.0)) != 0
    reward_targets = inputs.pop("reward_targets", None)
    event_labels = inputs.pop("event_labels", None)
    clarity_reference = inputs.pop("clarity_reference", None)
    flow_mode = getattr(pipe, "local_flow_mode", "release")
    mismatch_flow = flow_mode in ("reward_mismatch", "reward_mismatch_fixed")
    use_severity = flow_mode == "reward_mismatch"
    output = flow_match_forward(
        pipe, defer_local_flow=mismatch_flow,
        **inputs,
    )
    flow_loss = output["flow_loss"]
    sigma = output["sigma"]
    pipe.loss_metrics = {
        "flow_loss": flow_loss.detach(),
        "noise_sigma": sigma.detach().mean(),
        **output["flow_metrics"],
    }

    if mismatch_flow:
        reward, weight, mask, metrics = stage2_clarity_reward(
            pipe, output["clean_latents"], output["input_latents"], output["history_t"], sigma,
            reward_targets=reward_targets, event_labels=event_labels, clarity_reference=clarity_reference if use_severity else None, return_window_severity=use_severity,
        )
        error, timestep_weight, flow_start = output["deferred_flow"]
        if flow_start != output["history_t"]:
            # The local objective applies only to future groups; other flow groups keep their global term.
            mask = torch.nn.functional.pad(mask, (0, 0, 0, 0, output["history_t"] - flow_start, 0))
        # Apply severity outside the normalized spatial mean so even one error keeps its magnitude.
        beta = pipe.local_flow_weight * metrics.pop("window_severity") if use_severity else error.new_tensor(pipe.local_flow_weight)
        flow_loss, flow_metrics = mix_weighted_flow(error, mask, beta, timestep_weight)
        flow_metrics["local_flow_effective_weight"] = beta.mean().detach()
        pipe.loss_metrics.update(flow_metrics)
        pipe.loss_metrics.update(metrics)
        pipe.loss_metrics.update(flow_loss=flow_loss.detach(), reward_mse=reward.detach(), stage2_weight=weight.detach())
        return flow_loss + weight * reward

    if stage2_enabled and getattr(pipe, "stage2_reward", None) is not None:
        reward_mse, stage2_weight = stage2_reward_loss(
            pipe, output["clean_latents"], output["input_latents"], output["history_t"], sigma,
            reward_targets=reward_targets, event_labels=event_labels, gt_cache_key=inputs.get("vae_latent_cache_key"),
        )
        pipe.loss_metrics.update({
            "reward_mse": reward_mse.detach(),
            "stage2_weight": stage2_weight.detach(),
        })
        return flow_loss + stage2_weight * reward_mse

    if stage2_enabled:
        prior_kl, stage2_weight, per_step = stage2_prior_loss(
            pipe, output["clean_latents"], inputs, sigma,
        )
        pipe.loss_metrics.update({
            "prior_kl": prior_kl.detach(),
            "stage2_weight": stage2_weight.detach(),
        })
        pipe.loss_metrics.update({
            f"prior_kl_t{logical_step:02d}": per_step[:, offset].mean()
            for offset, logical_step in enumerate(range(4, 4 + per_step.shape[1]))
        })
        return flow_loss + stage2_weight * prior_kl

    if getattr(pipe, "joint_loss_weight", 0):
        from .joint_supervision import joint_point_loss
        future = output["clean_latents"][:, :, output["history_t"]:]
        coordinate, visibility = joint_point_loss(pipe.joint_readout, future, joint_targets)
        joint_loss = coordinate + visibility
        pipe.loss_metrics.update(joint_loss=joint_loss.detach(), joint_coordinate=coordinate.detach(),
                                 joint_visibility=visibility.detach())
        flow_loss = flow_loss + pipe.joint_loss_weight * output["flow_timestep_weight"] * joint_loss

    if getattr(pipe, "gripper_geometry_weight", 0):
        from .gripper_geometry import gripper_geometry_loss
        geometry = gripper_geometry_loss(pipe, output["clean_latents"], output["history_t"], gripper_target)
        pipe.loss_metrics["gripper_geometry"] = geometry.detach()
        flow_loss = flow_loss + pipe.gripper_geometry_weight * geometry

    return flow_loss
