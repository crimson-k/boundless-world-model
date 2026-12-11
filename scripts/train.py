import argparse
import json
import os
import sys
from pathlib import Path

import accelerate
import torch
from accelerate.utils import DistributedType
from diffsynth.core import ModelConfig
from diffsynth.diffusion import (
    DiffusionTrainingModule,
    DirectDistillLoss,
    launch_data_process_task,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.graceful_exit import GracefulExit
from wan_video_action.data import build_train_dataset
from wan_video_action.logger import ModelLogger
from wan_video_action.loss import FlowMatchSFTLossWanAction
from wan_video_action.parsers import merge_yaml_and_args, prepare_model_config, resolve_data_keys, add_general_config
from wan_video_action.pipelines.wan_video_action import WanVideoActionPipeline
from wan_video_action.rollout import one_pass_history, rollout_history
from wan_video_action.runner import launch_training_task
from wan_video_action.stage2_reward import LatentRewardModel
from wan_video_action.stage2_semantic import initialize_stage2_distiller
from wan_video_action.utils import set_global_seed
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        num_history_frames=1,
        history_template_sampling=0,
        action_dim=14,
        action_mode="adaln",
        args=None,
    ):
        super().__init__()

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        if args.modes["text"] == "t5":
            tokenizer_config = ModelConfig(tokenizer_path)
        else:
            tokenizer_config = None
        self.pipe = WanVideoActionPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            action_dim=action_dim,
            action_mode=action_mode,
            projected_action_condition=args.projected_action_condition,
        )
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        if args.stage2_loss_weight and num_history_frames != 9:
            raise ValueError("Stage 2 requires num_history_frames=9")
        if args.stage2_loss_weight and set(args.trainable) not in ({"dit"}, {"dit", "action_encoder"}):
            raise ValueError("Stage 2 BWM training supports dit with an optional action_encoder")
        if args.stage2_reward_path:
            self.pipe.reward_supervision = args.reward_supervision
            if args.stage2_teacher_path:
                raise ValueError("Select either paired reward MSE or a legacy Stage 2 teacher")
            self.pipe.stage2_loss_weight = float(args.stage2_loss_weight)
            self.pipe.stage2_weight_schedule = args.stage2_weight_schedule
            if args.stage2_loss_weight:
                # Frozen readout stays outside optimizer and FSDP state, as with the legacy evaluator.
                reward = LatentRewardModel.from_bundle(args.stage2_reward_path)
                object.__setattr__(self.pipe, "stage2_reward", reward)
        else:
            initialize_stage2_distiller(
                self.pipe,
                teacher_path=args.stage2_teacher_path,
                loss_weight=args.stage2_loss_weight,
                weight_schedule=args.stage2_weight_schedule,
            )
        self.pipe.local_flow_mode = getattr(args, "local_flow_mode", "release")
        if self.pipe.local_flow_mode in ("reward_mismatch", "reward_mismatch_fixed"):
            reward = getattr(self.pipe, "stage2_reward", None)
            if getattr(reward, "clarity_readout", None) is None or args.reward_supervision != "annotation":
                raise ValueError("Mismatch-driven flow requires a clarity reward bundle and GT annotation")
        self.pipe.local_flow_weight = float(getattr(args, "local_flow_weight", 0.0))
        if not 0 <= self.pipe.local_flow_weight <= 1:
            raise ValueError("--local_flow_weight must be in [0, 1]")
        if self.pipe.local_flow_weight and (args.width, args.height) != (320, 240):
            raise ValueError("The current interaction projection is calibrated for 320x240 RoboTwin")
        self.pipe.joint_loss_weight = args.joint_loss_weight
        if args.joint_loss_weight:
            if args.joint_loss_weight < 0 or not (args.joint_target_root and args.joint_readout_path):
                raise ValueError("Joint supervision needs a positive weight, projected targets and a readout")
            if (args.height, args.width, num_history_frames) != (240, 320, 9) or args.modes["action"] != "adaln":
                raise ValueError("Joint supervision requires the 320x240, 9-history-frame AdaLN configuration")
            if args.stage2_loss_weight or self.pipe.local_flow_weight or args.gripper_geometry_weight:
                raise ValueError("Joint supervision is paired with global Flow in this training configuration")
            from wan_video_action.joint_supervision import load_joint_readout
            # Keep the frozen readout outside optimizer and the resumable FSDP state.
            object.__setattr__(self.pipe, "joint_readout", load_joint_readout(args.joint_readout_path, device))
        self.pipe.gripper_geometry_weight = args.gripper_geometry_weight
        if args.gripper_geometry_weight:
            if args.stage2_loss_weight or self.pipe.local_flow_weight or args.projected_action_condition:
                raise ValueError("Gripper geometry expects standard flow and AdaLN conditioning")
            if args.modes["vae"] != "raw" or (args.width, args.height, num_history_frames) != (320, 240, 9):
                raise ValueError("Gripper geometry requires the 320x240 VAE decoder and 9 history frames")
            if not all((args.gripper_sam_path, args.gripper_decoder_path, args.gripper_mask_root)):
                raise ValueError("Gripper geometry requires projected masks and frozen SAM3 weights")
            from wan_video_action.gripper_geometry import GripperSilhouette
            if min(args.gripper_frame_batch, args.gripper_vae_chunk_groups) < 1:
                raise ValueError("Gripper frame batch and VAE chunk size must be positive")
            self.pipe.gripper_vae_chunk_groups = args.gripper_vae_chunk_groups
            reader = GripperSilhouette(args.gripper_sam_path, args.gripper_decoder_path, device,
                                       args.gripper_sam_size, args.gripper_frame_batch)
            object.__setattr__(self.pipe, "gripper_silhouette", reader)
        self._original_trainable_param_names = super().trainable_param_names()

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.self_forcing_steps = getattr(args, "self_forcing_steps", 0)
        self.one_pass_history = getattr(args, "one_pass_history", False)
        self.one_pass_tail_groups = getattr(args, "one_pass_tail_groups", 0)
        self.one_pass_reuse_updates = getattr(args, "one_pass_reuse_updates", 0)
        if self.one_pass_reuse_updates < 0 or (self.one_pass_reuse_updates and not self.one_pass_history):
            raise ValueError("History reuse requires one-pass history and a nonnegative refresh interval")
        self.history_cache = {}
        self.history_weight_step = 0
        self.history_stats = [0] * 8
        if self.one_pass_tail_groups and (not self.one_pass_history or 1+4*(self.one_pass_tail_groups-1) < num_history_frames-1):
            raise ValueError("The one-pass decoder tail must cover the generated history")
        if self.one_pass_history and (self.self_forcing_steps or not args.vae_latent_cache_dir):
            raise ValueError("One-pass history requires the VAE window cache and excludes iterative rollout")
        if self.self_forcing_steps < 0:
            raise ValueError("self_forcing_steps must be nonnegative")
        if self.self_forcing_steps or self.one_pass_history:
            if task != "sft" or args.modes["action"] != "adaln" or not history_template_sampling:
                raise ValueError("Self-forcing requires SFT with action AdaLN and temporal history sampling")
            self.pipe.use_gradient_checkpointing = False
            self.pipe.use_gradient_checkpointing_offload = False
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLossWanAction(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLossWanAction(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.num_history_frames = num_history_frames
        self.history_template_sampling = int(history_template_sampling)
        self.use_precomputed_latents = args.modes["vae"] == "emb"

    def loss_metrics(self):
        return getattr(self.pipe, "loss_metrics", {})

    def trainable_param_names(self):
        names = getattr(self, "_original_trainable_param_names", None)
        return names if names is not None else super().trainable_param_names()

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][:, :, 0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][:, :, -1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared

    def get_pipeline_inputs(self, data):
        cached = data.get("cached_vae_latents")
        if self.use_precomputed_latents or cached is not None:
            precomputed_latents = data["latents"] if cached is None else cached["input_latents"]
            if not torch.is_tensor(precomputed_latents) or precomputed_latents.ndim != 5:
                raise TypeError(
                    f"Expected latent tensor with shape (V,C,T,H,W), got {type(precomputed_latents).__name__}."
                )
            input_video = None
            action = data.get("action")
            if hasattr(action, "shape") and len(action.shape) >= 2:
                sample_num_frames = int(action.shape[1])
            else:
                sample_num_frames = 1 + 4 * (int(precomputed_latents.shape[2]) - 1)
            upsampling_factor = int(getattr(self.pipe.vae, "upsampling_factor", 8))
            height = int(precomputed_latents.shape[-2]) * upsampling_factor
            width = int(precomputed_latents.shape[-1]) * upsampling_factor
        else:
            input_video = data["video"]
            if not torch.is_tensor(input_video) or input_video.ndim != 5:
                raise TypeError(f"Expected raw video tensor with shape (V,C,T,H,W), got {type(input_video).__name__}.")
            precomputed_latents = None
            sample_num_frames = int(input_video.shape[2])
            height = int(input_video.shape[-2])
            width = int(input_video.shape[-1])

        inputs_posi = {
            "prompt": data.get("prompt"),
            "prompt_emb": data.get("prompt_emb"),
        }
        inputs_nega = {
            "negative_prompt": data.get("negative_prompt"),
            "prompt_emb": data.get("negative_prompt_emb"),
        }
        inputs_shared = {
            "input_video": input_video,
            "precomputed_latents": precomputed_latents,
            "precomputed_history_latents": None if cached is None else cached["history_latents"],
            "action": data.get("action"),
            "height": height,
            "width": width,
            "num_frames": sample_num_frames,
            "num_history_frames": self.num_history_frames,
            "history_template_sampling": self.history_template_sampling,
            "temporal_future_start": data.get("temporal_future_start"),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            "stage2_eef": data.get("stage2_eef"),
            "vae_latent_cache_key": data.get("vae_latent_cache_key"),
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        if self.one_pass_history:
            inputs[0]["precomputed_history_latents"] = one_pass_history(self, inputs[0], data)
        elif self.self_forcing_steps:
            shared = inputs[0]
            shared["precomputed_history_latents"] = rollout_history(
                self.pipe, data["rollout_first_frame"], data["rollout_actions"],
                int(data["temporal_future_start"]), self.num_history_frames,
                shared["num_frames"], self.self_forcing_steps,
            )
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        if "reward_targets" in data:
            inputs[0]["reward_targets"] = data["reward_targets"]
        if "event_labels" in data:
            inputs[0]["event_labels"] = data["event_labels"]
        if "clarity_reference" in data:
            inputs[0]["clarity_reference"] = data["clarity_reference"]
        if "local_flow_mask" in data:
            inputs[0]["local_flow_mask"] = data["local_flow_mask"]
        if "gripper_mask" in data:
            inputs[0]["gripper_mask"] = data["gripper_mask"]
        if "joint_targets" in data:
            inputs[0]["joint_targets"] = data["joint_targets"]
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="WAN Video Action training script.")
    parser.add_argument("--reward_supervision", choices=("annotation", "teacher"), default="annotation")
    parser.add_argument("--final_weights_only", action="store_true",
                        help="Export inference weights at the final step and keep resume checkpoints separate")
    parser.add_argument("--local_flow_weight", type=float, default=0.0,
                        help="Fraction of flow loss assigned to local interaction regions")
    parser.add_argument("--local_flow_mode", choices=("release", "reward_mismatch", "reward_mismatch_fixed"), default="release",
                        help="Use the simulator release mask or the six-channel reward mismatch")
    parser.add_argument("--one_pass_reuse_updates", type=int, default=0, help="Refresh a window when its generated history is this many optimizer updates old (0 disables reuse)")
    parser.add_argument("--one_pass_tail_groups", type=int, default=0, help="Latent groups to decode for history (0 uses the whole previous window)")
    parser.add_argument("--one_pass_history", action="store_true", help="Condition on decoded one-pass reconstructions of the preceding window")
    parser.add_argument("--self_forcing_steps", type=int, default=0, help="Denoising steps per generated history window (0 disables rollout; inference uses 50)")
    parser.add_argument("--joint_loss_weight", type=float, default=0.0)
    parser.add_argument("--gripper_geometry_weight", type=float, default=0)
    parser.add_argument("--gripper_sam_path")
    parser.add_argument("--gripper_decoder_path")
    parser.add_argument("--gripper_mask_root")
    parser.add_argument("--gripper_sam_size", type=int, default=1008)
    parser.add_argument("--gripper_frame_batch", type=int, default=4)
    parser.add_argument("--gripper_vae_chunk_groups", type=int, default=3)
    parser = add_general_config(parser)
    return parser


def build_training_module(args, model_config, device):
    return WanTrainingModule(
        model_paths=json.dumps(model_config["model_paths_list"]),
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=model_config["tokenizer_path"],
        trainable_models=",".join(args.trainable),
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device=device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        num_history_frames=args.num_history_frames,
        history_template_sampling=args.history_template_sampling,
        action_dim=args.action_dim,
        action_mode=args.modes["action"],
        args=args,
    )


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()

    if args.config is not None:
        args = merge_yaml_and_args(args.config, parser, args)

    if args.batch_size != 1:
        raise ValueError("BWM training requires batch_size=1; adjust gradient_accumulation_steps instead")

    set_global_seed(args.seed, deterministic=args.deterministic)
    model_config = prepare_model_config(args)
    args = resolve_data_keys(args, stage="train")
    if args.projected_action_condition and "action_encoder" not in args.trainable:
        args.trainable = [*args.trainable, "action_encoder"]
    print("[resolved_config] projected_action_condition:", args.projected_action_condition)
    trainable_models = ",".join(args.trainable)

    print("[resolved_config] model_config_path:", args.model_config_path)
    print("[resolved_config] model_paths:", args.model_paths)
    print("[resolved_config] resolved_model_paths:", model_config["model_paths_list"])
    print("[resolved_config] model.weights:", args.weights)
    print("[resolved_config] dataset.data_keys:", args.data_keys)
    print("[resolved_config] train_metadata_path:", args.dataset_metadata_path)
    print("[resolved_config] val_metadata_path:", args.val_dataset_metadata_path)
    print("[resolved_config] training.trainable:", args.trainable)
    print("[resolved_config] model.modes:", args.modes)
    print("[resolved_config] dit_mode:", args.modes["dit"])
    print("[resolved_config] text_mode:", args.modes["text"])
    print("[resolved_config] image_mode:", args.modes["image"])
    print("[resolved_config] vae_mode:", args.modes["vae"])
    print("[resolved_config] action_mode:", args.modes["action"])
    print("[resolved_config] action_type:", args.action_type)
    print("[resolved_config] trainable_models:", trainable_models)
    print("[resolved_config] height,width,num_frames:", args.height, args.width, args.num_frames)
    print("[resolved_config] num_history_frames:", args.num_history_frames)
    print("[resolved_config] history_template_sampling:", args.history_template_sampling)
    print("[resolved_config] spatial_division_factor:", args.spatial_division_factor)
    print("[resolved_config] one_pass_history:", args.one_pass_history)
    print("[resolved_config] self_forcing_steps:", args.self_forcing_steps)
    print("[resolved_config] max_train_steps:", args.max_train_steps)
    print("[resolved_config] deterministic:", args.deterministic)
    print("[resolved_config] stage2_teacher_path:", args.stage2_teacher_path)
    print("[resolved_config] stage2_reward_path:", args.stage2_reward_path)
    if args.stage2_reward_path:
        print("[resolved_config] reward_supervision:", args.reward_supervision)
    print("[resolved_config] stage2_loss_weight:", args.stage2_loss_weight)
    print("[resolved_config] joint_loss_weight:", args.joint_loss_weight)
    print("[resolved_config] gripper_geometry_weight:", args.gripper_geometry_weight)
    print("[resolved_config] local_flow_weight:", args.local_flow_weight)
    print("[resolved_config] local_flow_mode:", args.local_flow_mode)
    print("[resolved_config] stage2_weight_schedule:", args.stage2_weight_schedule)
    loggers = [name for name in ("wandb", "swanlab") if getattr(args, f"use_{name}", False)]
    use_fsdp = os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
    accumulation_plugin = accelerate.utils.GradientAccumulationPlugin(
        num_steps=args.gradient_accumulation_steps,
        sync_each_batch=use_fsdp and bool(args.fsdp_sync_each_batch),
    )
    accelerator = accelerate.Accelerator(
        gradient_accumulation_plugin=accumulation_plugin,
        mixed_precision=args.mixed_precision,
        log_with=loggers or None,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    accelerator.print(
        f"[resolved_config] world_size={accelerator.num_processes} "
        f"batch_size={args.batch_size} gradient_accumulation_steps={args.gradient_accumulation_steps} "
        f"global_batch={accelerator.num_processes * args.batch_size * args.gradient_accumulation_steps}"
    )

    train_dataset = build_train_dataset(args)
    val_dataset = None
    if args.val_dataset_metadata_path and not args.task.endswith(":data_process"):
        val_dataset = build_train_dataset(args, metadata_path=args.val_dataset_metadata_path, repeat=1)

    model = build_training_module(
        args,
        model_config,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
    )
    if accelerator.distributed_type == DistributedType.FSDP:
        accelerator.state.fsdp_plugin.ignored_modules = [model.pipe.vae]

    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        weights_only_step=args.max_train_steps if args.final_weights_only else None,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher = launcher_map[args.task]
    if args.task.endswith(":data_process"):
        launcher(accelerator, train_dataset, model, model_logger, args=args)
    else:
        graceful_exit = GracefulExit(accelerator)
        launcher(
            accelerator,
            train_dataset,
            val_dataset,
            model,
            model_logger,
            args=args,
            graceful_exit=graceful_exit,
        )
