import datetime
import json
import hashlib
import os
import random
import time
from pathlib import Path

from accelerate import skip_first_batches
from accelerate.utils import DistributedType, set_seed
import numpy as np
import torch
from diffsynth.diffusion.runner import initialize_deepspeed_gradient_checkpointing
from tqdm import tqdm

from wan_video_action.logger import TrainingLogger


class WindowSampler(torch.utils.data.Sampler):
    """Shuffle each pool before drawing from it again, then mix the pools."""
    def __init__(self, groups, seed):
        self.groups = groups
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return sum(group["draws"] for group in self.groups)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        selected = []
        for group in self.groups:
            pool = list(group["indices"])
            remaining = group["draws"]
            if remaining and not pool:
                raise ValueError("Cannot draw windows from an empty pool")
            while remaining:
                rng.shuffle(pool)
                count = min(remaining, len(pool))
                selected.extend(pool[:count])
                remaining -= count
        rng.shuffle(selected)
        return iter(selected)


def launch_training_task(
    accelerator,
    train_dataset,
    val_dataset,
    model,
    model_logger,
    args,
    graceful_exit=None,
):
    os.makedirs(args.output_path, exist_ok=True)

    optimizer_kwargs = {}
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        optimizer_kwargs = {"foreach": False, "fused": False}
    if getattr(args, "fused_adamw", False):
        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            raise ValueError("fused_adamw is only supported by the native PyTorch optimizer")
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        model.trainable_modules(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        **optimizer_kwargs,
    )
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    dataloader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "collate_fn": lambda x: x[0],
        "num_workers": args.dataset_num_workers,
        "pin_memory": True,
    }
    if args.dataset_num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = 1
    train_sampler = None
    if getattr(args, "sampling_plan", None):
        plan = json.loads(Path(args.sampling_plan).read_text())
        digest = hashlib.sha256(Path(args.dataset_metadata_path).read_bytes()).hexdigest()
        if plan["metadata_sha256"] != digest:
            raise ValueError("Sampling plan and training metadata do not match")
        train_sampler = WindowSampler(plan["groups"], args.seed)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, sampler=train_sampler, **dataloader_kwargs)
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = torch.utils.data.DataLoader(val_dataset, **dataloader_kwargs)

    training_logger = TrainingLogger(accelerator, args.output_path, args=args)
    training_logger.init_trackers()
    accelerator.register_for_checkpointing(model_logger)

    if val_dataloader is None:
        model, optimizer, train_dataloader, scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, scheduler
        )
    else:
        model, optimizer, train_dataloader, val_dataloader, scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, scheduler
        )
    initialize_deepspeed_gradient_checkpointing(accelerator)

    start_epoch = 0
    if args.resume_from:
        accelerator.print(f"Resuming training from full state: {args.resume_from}")
        model_logger.load_training_state(accelerator, args.resume_from)
        if getattr(args, "fused_adamw", False):
            # Checkpoint 中的旧 param_groups 会覆盖优化器构造参数。
            for group in optimizer.param_groups:
                group.update(fused=True, foreach=False)
                for parameter in group["params"]:
                    state = optimizer.state.get(parameter, {})
                    if "step" in state:
                        state["step"] = state["step"].to(parameter.device)
        saved_world_size = len(list(Path(args.resume_from).glob("random_states_*.pkl")))
        assert saved_world_size > 0, "Full training checkpoint must include rank RNG states"
        if saved_world_size != accelerator.num_processes:
            consumed_samples = model_logger.batch_in_epoch * saved_world_size
            assert consumed_samples % accelerator.num_processes == 0, "Resume position must align to the new world size"
            model_logger.batch_in_epoch = consumed_samples // accelerator.num_processes
            accelerator.print(
                f"Resharded resume: {saved_world_size} -> {accelerator.num_processes} ranks; "
                f"batch_in_epoch={model_logger.batch_in_epoch}"
            )
            if accelerator.process_index >= saved_world_size:
                set_seed(args.seed, device_specific=True)
        start_epoch = model_logger.epoch_id
        accelerator.print(
            f"Restored step={model_logger.num_steps}, epoch={start_epoch}, "
            f"batch_in_epoch={model_logger.batch_in_epoch}, lr={scheduler.get_last_lr()[0]}"
        )

    epoch_id = start_epoch
    skip_batches = model_logger.batch_in_epoch if args.resume_from else 0
    resume_rng_state = None
    if skip_batches:
        resume_rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
    resume_rng_restored = False
    last_step_time = time.monotonic()
    interrupted = False
    interruption_split = None
    while model_logger.num_steps < args.max_train_steps:
        train_loss = 0.0
        loss_count = 0
        loss_metric_totals = {}
        optimizer.zero_grad()
        epoch_label = (epoch_id + 1) * args.dataset_repeat - 1

        if train_sampler is not None:
            train_sampler.epoch = epoch_id
        epoch_dataloader = skip_first_batches(train_dataloader, skip_batches) if skip_batches else train_dataloader
        progress_bar = tqdm(epoch_dataloader, disable=not accelerator.is_local_main_process)
        for local_batch_idx, data in enumerate(progress_bar):
            batch_idx = skip_batches + local_batch_idx
            completed_update = False
            if resume_rng_state is not None and not resume_rng_restored:
                random.setstate(resume_rng_state["python"])
                np.random.set_state(resume_rng_state["numpy"])
                torch.set_rng_state(resume_rng_state["torch"])
                if resume_rng_state["cuda"] is not None:
                    torch.cuda.set_rng_state_all(resume_rng_state["cuda"])
                resume_rng_restored = True
            if getattr(args, "one_pass_reuse_updates", 0):
                accelerator.unwrap_model(model).history_weight_step = model_logger.num_steps
            with accelerator.accumulate(model):
                if getattr(train_dataset, "load_from_cache", False):
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                train_loss = train_loss + loss.detach().float()
                loss_count += 1
                for name, value in accelerator.unwrap_model(model).loss_metrics().items():
                    loss_metric_totals[name] = loss_metric_totals.get(name, 0.0) + value.detach().float().mean()
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    grad_norm = float(accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    completed_update = True

                    now = time.monotonic()
                    step_time = now - last_step_time
                    last_step_time = now

                    averages = (torch.stack((train_loss, *loss_metric_totals.values())) / loss_count).tolist()
                    avg_loss, *metric_averages = averages
                    averaged_loss_metrics = dict(zip(loss_metric_totals, metric_averages))
                    model_logger.on_step_end(
                        accelerator,
                        model,
                        args.save_steps,
                        epoch_id=epoch_id,
                        batch_in_epoch=batch_idx + 1,
                    )
                    train_loss = 0.0
                    loss_count = 0
                    loss_metric_totals = {}

                    learning_rate = scheduler.get_last_lr()[0]
                    metrics = {
                        "step": model_logger.num_steps,
                        "epoch": epoch_label,
                        "batch_in_epoch": batch_idx + 1,
                        "loss": avg_loss,
                        "lr": learning_rate,
                        "grad_norm": grad_norm,
                        "step_time_seconds": step_time,
                        **averaged_loss_metrics,
                    }
                    if getattr(args, "one_pass_reuse_updates", 0):
                        reader = accelerator.unwrap_model(model)
                        local = torch.tensor(reader.history_stats, device=accelerator.device)
                        counts = accelerator.gather(local[None]).view(-1, 8)
                        sums = counts.sum(0).tolist()
                        metrics.update(history_reused=sums[0], history_generated=sums[3]+sums[6],
                                       history_anchor=sums[7], history_age_max=int(counts[:,2].max()),
                                       history_age_mean=sums[1]/max(1,sums[0]),
                                       history_refreshed=sums[3], history_refresh_max=int(counts[:,5].max()),
                                       history_refresh_mean=sums[4]/max(1,sums[3]))
                        reader.history_stats = [0] * 8
                    training_logger.log_step(metrics, step=model_logger.num_steps)

                    postfix = {
                        "step": model_logger.num_steps,
                        "loss": avg_loss,
                        "lr": learning_rate,
                        "grad_norm": grad_norm,
                    }
                    next_save_steps = args.save_steps - (model_logger.num_steps % args.save_steps)
                    if next_save_steps == 0:
                        next_save_steps = args.save_steps
                    eta_steps = next_save_steps
                    eta_label = "next_save_eta"
                    remaining_train_steps = args.max_train_steps - model_logger.num_steps
                    if remaining_train_steps < eta_steps:
                        eta_steps = remaining_train_steps
                        eta_label = "train_end_eta"
                    postfix["next_save_steps"] = next_save_steps
                    postfix[eta_label] = str(datetime.timedelta(seconds=max(0, int(step_time * eta_steps))))
                    training_logger.update_progress_bar(progress_bar, postfix)

                    should_validate = val_dataloader is not None and (
                        model_logger.num_steps % args.save_steps == 0
                        or model_logger.num_steps >= args.max_train_steps
                    )
                    if should_validate:
                        val_loss, interrupted = validate(
                            model,
                            val_dataloader,
                            val_dataset,
                            accelerator,
                            graceful_exit=graceful_exit,
                        )
                        if interrupted:
                            interruption_split = "validation"
                        if not interrupted:
                            training_logger.log_validation(val_loss, step=model_logger.num_steps)
                            accelerator.print(f"Validation loss at step {model_logger.num_steps}: {val_loss:.6f}")

            if graceful_exit is not None and completed_update and not interrupted:
                graceful_exit.batch = batch_idx + 1
                interrupted = graceful_exit.sync()
                if interrupted:
                    interruption_split = "train"
            if interrupted and completed_update:
                if interruption_split == "train":
                    graceful_exit.batch = batch_idx + 1
                graceful_exit.save(model_logger, split=interruption_split)
                break
            if model_logger.num_steps >= args.max_train_steps:
                break
        if interrupted:
            break
        skip_batches = 0
        epoch_id += 1
    if not interrupted:
        model_logger.on_training_end(accelerator, model, args.save_steps)
    training_logger.close("paused" if interrupted else "complete")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


@torch.no_grad()
def validate(model, dataloader, dataset, accelerator, graceful_exit=None):
    training_states = [(module, module.training) for module in model.modules()]
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    model.eval()
    loss_sum = 0.0
    loss_count = 0
    interrupted = False
    for batch_idx, data in enumerate(
        tqdm(dataloader, desc="Validation", disable=not accelerator.is_local_main_process)
    ):
        if getattr(dataset, "load_from_cache", False):
            loss = model({}, inputs=data)
        else:
            loss = model(data)
        losses = accelerator.gather_for_metrics(loss.detach().float().reshape(1))
        loss_sum += losses.sum().item()
        loss_count += losses.numel()
        if graceful_exit is not None:
            graceful_exit.batch = batch_idx + 1
            interrupted = graceful_exit.sync()
            if interrupted:
                break
    for module, training in training_states:
        module.training = training
    torch.set_rng_state(torch_rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state)
    return loss_sum / loss_count, interrupted
