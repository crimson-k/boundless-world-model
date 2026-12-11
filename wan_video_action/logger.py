import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from diffsynth.diffusion.runner import ModelLogger as DiffSynthModelLogger


class TrainingLogger:
    def __init__(self, accelerator, output_path, args):
        self.accelerator = accelerator
        self.output_path = output_path
        self.args = args
        self.metric_log_path = os.path.join(output_path, "train_metrics.jsonl")
        self.tracker_names = [name for name in ("wandb", "swanlab") if getattr(args, f"use_{name}")]

        if accelerator.is_main_process:
            os.makedirs(output_path, exist_ok=True)
        accelerator.wait_for_everyone()
        metric_log_path = self.metric_log_path if accelerator.is_main_process else os.devnull
        self.metric_log_file = open(metric_log_path, "a", encoding="utf-8")

        self._publish_live_run("running")

    def _publish_live_run(self, status):
        if not self.accelerator.is_main_process:
            return
        run_path = Path(self.output_path).resolve()
        registry = Path(__file__).resolve().parents[1] / "outputs" / "training" / ".live_runs"
        registry.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(run_path).encode()).hexdigest()[:20]
        target = registry / f"{key}.json"
        temporary = target.with_suffix(".partial")
        temporary.write_text(json.dumps({
            "path": str(run_path), "name": self.run_name,
            "max_steps": self.args.max_train_steps, "status": status,
        }) + "\n", encoding="utf-8")
        temporary.replace(target)


    @property
    def run_name(self):
        return self.args.run_name or self.output_path

    def init_trackers(self):
        if not self.tracker_names:
            return

        accelerator_tracker_names = {str(tracker) for tracker in self.accelerator.log_with}
        missing_tracker_names = set(self.tracker_names) - accelerator_tracker_names
        if missing_tracker_names:
            raise ValueError(f"Accelerator is missing requested trackers: {sorted(missing_tracker_names)}")

        tracker_init_kwargs = {}
        if self.args.use_wandb:
            tracker_init_kwargs["wandb"] = {"name": self.run_name}
        if self.args.use_swanlab:
            tracker_init_kwargs["swanlab"] = {"name": self.run_name}

        self.accelerator.init_trackers(
            project_name=self.run_name,
            config=vars(self.args),
            init_kwargs=tracker_init_kwargs,
        )

    def print_resolved_config(self, items):
        for name, value in items:
            self.accelerator.print(f"[resolved_config] {name}:", value)

    def log_step(self, metrics, step):
        self.metric_log_file.write(json.dumps(metrics, sort_keys=True) + "\n")
        self.metric_log_file.flush()

        if self.tracker_names:
            remote_metrics = {
                "train/loss": metrics["loss"],
                "train/lr": metrics["lr"],
                "train/grad_norm": metrics["grad_norm"],
                "train/epoch": metrics["epoch"],
                "train/batch_in_epoch": metrics["batch_in_epoch"],
            }
            for name, value in metrics.items():
                if name not in {"step", "epoch", "batch_in_epoch", "loss", "lr", "grad_norm"}:
                    remote_metrics[f"train/{name}"] = value
            self.accelerator.log(remote_metrics, step=step)

    def log_validation(self, val_loss, step):
        metrics = {"step": step, "val/loss": val_loss}
        self.metric_log_file.write(json.dumps(metrics, sort_keys=True) + "\n")
        self.metric_log_file.flush()
        if self.tracker_names:
            self.accelerator.log({"val/loss": val_loss}, step=step)

    def update_progress_bar(self, progress_bar, postfix):
        progress_bar.set_postfix(postfix)

    def close(self, status="complete"):
        self.metric_log_file.close()
        self._publish_live_run(status)
        if self.tracker_names:
            self.accelerator.end_training()


class ModelLogger(DiffSynthModelLogger):
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x: x,
                 weights_only_step=None):
        super().__init__(
            output_path,
            remove_prefix_in_ckpt=remove_prefix_in_ckpt,
            state_dict_converter=state_dict_converter,
        )
        self.epoch_id = 0
        self.batch_in_epoch = 0
        self._saved_state_steps = set()
        self.weights_only_step = weights_only_step

    @property
    def state_dir(self):
        return os.path.join(self.output_path, "states", f"step-{self.num_steps}")

    @property
    def state_metadata_path(self):
        return self.state_dir + ".json"

    def state_dict(self):
        return {
            "num_steps": self.num_steps,
            "epoch_id": self.epoch_id,
            "batch_in_epoch": self.batch_in_epoch,
        }

    def load_state_dict(self, state):
        self.num_steps = state["num_steps"]
        self.epoch_id = state["epoch_id"]
        self.batch_in_epoch = state["batch_in_epoch"]

    def set_progress(self, epoch_id, batch_in_epoch):
        self.epoch_id = epoch_id
        self.batch_in_epoch = batch_in_epoch

    def on_step_end(
        self,
        accelerator,
        model,
        save_steps,
        epoch_id,
        batch_in_epoch,
    ):
        self.num_steps += 1
        self.set_progress(epoch_id, batch_in_epoch)
        if self.num_steps % save_steps == 0:
            self.save_checkpoint(accelerator, model)

    def on_training_end(self, accelerator, model, save_steps):
        if self.num_steps % save_steps != 0:
            self.save_checkpoint(accelerator, model)

    def save_checkpoint(self, accelerator, model):
        if self.num_steps in self._saved_state_steps:
            accelerator.print(f"Training state for step {self.num_steps} already saved at {self.state_dir}")
            return self.state_dir
        if os.path.exists(self.state_dir) or os.path.exists(self.state_metadata_path):
            raise FileExistsError(f"Refusing to overwrite existing training state: {self.state_dir}")

        if self.num_steps == self.weights_only_step:
            name = f"step-{self.num_steps}.safetensors"
            path = os.path.join(self.output_path, name)
            if os.path.exists(path):
                raise FileExistsError(f"Refusing to overwrite existing model checkpoint: {path}")
            pending = f"step-{self.num_steps}.pending.safetensors"
            with self.fsdp_state_dict_type(accelerator, "FULL_STATE_DICT", offload_to_cpu=True):
                self.save_model(accelerator, model, pending)
            if accelerator.is_main_process:
                os.rename(os.path.join(self.output_path, pending), path)
            accelerator.wait_for_everyone()
            self._saved_state_steps.add(self.num_steps)
            return path
        if getattr(accelerator.state, "fsdp_plugin", None) is not None:
            return self.save_training_state(accelerator, sharded=True)
        else:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
            return self.save_training_state(accelerator)

    @contextmanager
    def fsdp_state_dict_type(self, accelerator, state_dict_type=None, offload_to_cpu=None):
        plugin = getattr(accelerator.state, "fsdp_plugin", None)
        if plugin is None or state_dict_type is None:
            yield
            return

        original = (
            plugin.state_dict_type,
            plugin.state_dict_config,
            plugin.optim_state_dict_config,
        )
        plugin.state_dict_type = state_dict_type
        plugin.state_dict_config = None
        plugin.optim_state_dict_config = None
        plugin.set_state_dict_type()
        if offload_to_cpu is not None:
            plugin.state_dict_config.offload_to_cpu = offload_to_cpu
            plugin.optim_state_dict_config.offload_to_cpu = offload_to_cpu
        try:
            yield
        finally:
            (
                plugin.state_dict_type,
                plugin.state_dict_config,
                plugin.optim_state_dict_config,
            ) = original

    def save_model(self, accelerator, model, file_name):
        path = os.path.join(self.output_path, file_name)
        if os.path.exists(path):
            raise FileExistsError(f"Refusing to overwrite existing model checkpoint: {path}")
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = unwrapped_model.export_trainable_state_dict(
                state_dict,
                remove_prefix=self.remove_prefix_in_ckpt,
            )
            state_dict = {
                name: value.to(unwrapped_model.pipe.torch_dtype)
                for name, value in state_dict.items()
            }
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            accelerator.save(state_dict, path, safe_serialization=True)

    def save_training_state(self, accelerator, sharded=False):
        state_dir = self.state_dir
        metadata_path = self.state_metadata_path
        if self.num_steps in self._saved_state_steps:
            accelerator.print(f"Training state for step {self.num_steps} already saved at {state_dir}")
            return state_dir
        if os.path.exists(state_dir) or os.path.exists(metadata_path):
            raise FileExistsError(f"Refusing to overwrite existing training state: {state_dir}")

        pending_state_dir = state_dir + ".pending"
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            # states 可能是软链接；先创建实际目录，避免链接目标缺失时保存失败。
            os.makedirs(os.path.realpath(os.path.dirname(state_dir)), exist_ok=True)
            if os.path.exists(pending_state_dir):
                shutil.rmtree(pending_state_dir)
        accelerator.wait_for_everyone()
        has_fsdp = getattr(accelerator.state, "fsdp_plugin", None) is not None
        state_dict_type = "SHARDED_STATE_DICT" if sharded and has_fsdp else None
        with self.fsdp_state_dict_type(accelerator, state_dict_type, offload_to_cpu=False):
            if state_dict_type == "SHARDED_STATE_DICT":
                self.save_fsdp_state(accelerator, pending_state_dir)
            else:
                accelerator.save_state(pending_state_dir)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            os.rename(pending_state_dir, state_dir)
            metadata = {
                "num_steps": self.num_steps,
                "epoch_id": self.epoch_id,
                "batch_in_epoch": self.batch_in_epoch,
                "state_dir": state_dir,
                "state_dict_type": state_dict_type or "FULL_STATE_DICT",
                "world_size": accelerator.num_processes,
            }
            os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, sort_keys=True)
                f.write("\n")
        accelerator.wait_for_everyone()
        self._saved_state_steps.add(self.num_steps)
        return state_dir

    def save_fsdp_state(self, accelerator, state_dir):
        from torch.distributed.checkpoint import FileSystemWriter, save
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        plugin = accelerator.state.fsdp_plugin
        for index, model in enumerate(accelerator._models):
            with FSDP.state_dict_type(
                model, plugin.state_dict_type, plugin.state_dict_config, plugin.optim_state_dict_config,
            ):
                # PyTorch 2.8 的 writer 会保留同一文件中所有 tensor 的 CPU 副本。
                # 每个 tensor 单独写入文件，避免保存时累计整份模型和优化器的主机内存。
                save(
                    {"model": model.state_dict()},
                    storage_writer=FileSystemWriter(
                        os.path.join(state_dir, f"pytorch_model_fsdp_{index}"),
                        single_file_per_rank=False,
                    ),
                )
                if index < len(accelerator._optimizers):
                    save(
                        {"optimizer": FSDP.optim_state_dict(model, accelerator._optimizers[index])},
                        storage_writer=FileSystemWriter(
                            os.path.join(state_dir, f"optimizer_{index}"),
                            single_file_per_rank=False,
                        ),
                    )

        models, optimizers = accelerator._models, accelerator._optimizers
        accelerator._models, accelerator._optimizers = [], []
        try:
            accelerator.save_state(state_dir)
        finally:
            accelerator._models, accelerator._optimizers = models, optimizers

    def load_training_state(self, accelerator, state_dir):
        sharded_model_dir = os.path.join(state_dir, "pytorch_model_fsdp_0")
        if not os.path.isdir(sharded_model_dir):
            accelerator.load_state(state_dir)
            return

        from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader, load
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_optimizer_state_dict, set_optimizer_state_dict,
        )

        with self.fsdp_state_dict_type(
            accelerator,
            "SHARDED_STATE_DICT",
            offload_to_cpu=False,
        ):
            optimizers = accelerator._optimizers
            accelerator._optimizers = []
            try:
                accelerator.load_state(state_dir)
            finally:
                accelerator._optimizers = optimizers

            for index, (model, optimizer) in enumerate(zip(accelerator._models, optimizers)):
                optimizer_dir = os.path.join(state_dir, f"optimizer_{index}")
                optimizer = optimizer.optimizer
                # 沿用 Stage 2-B 的加载方式，只为当前 rank 分配 Adam 状态。
                options = StateDictOptions(full_state_dict=False, cpu_offload=False)
                optimizer_state = get_optimizer_state_dict(model, optimizer, options=options)
                reader = FileSystemReader(optimizer_dir)
                paths = reader.read_metadata().planner_data
                checkpoint = {"optimizer": optimizer_state}
                flat_state = {}
                # Accelerate 按字段保存 param_groups，按 checkpoint 记录的路径读取。
                for name, path in paths.items():
                    value = checkpoint
                    for key in path:
                        value = value[key]
                    flat_state[name] = value
                # 保留这个字典，确保 lr 等非 tensor 字段也能写回。
                load(flat_state, storage_reader=reader, planner=DefaultLoadPlanner(
                    flatten_state_dict=False, flatten_sharded_tensors=False,
                ))
                for name, path in paths.items():
                    parent = checkpoint
                    for key in path[:-1]:
                        parent = parent[key]
                    parent[path[-1]] = flat_state[name]
                set_optimizer_state_dict(model, optimizer, optimizer_state, options=options)
