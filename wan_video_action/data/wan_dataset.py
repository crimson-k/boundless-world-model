import json
from pathlib import Path
import numpy as np
import torch

from .latent_cache import cache_settings, metadata_digest, source_fingerprint
from typing import Iterable, Optional

from diffsynth.core import UnifiedDataset

from wan_video_action.utils import load_action_stats

from .operators import LoadCobotAction, LoadRawEEF, ResolvePromptEmbPath, create_video_operator


class RoboTwinUnifiedDataset(UnifiedDataset):
    def __init__(
        self,
        base_path: str,
        metadata_path: str,
        repeat: int = 1,
        data_file_keys: Iterable[str] = ("video", "action"),
        main_data_operator=lambda x: x,
        special_operator_map: Optional[dict] = None,
        sample_indices: Optional[Iterable[int]] = None,
        temporal_template_sampling: bool = False,
        temporal_num_frames: Optional[int] = None,
        temporal_num_history_frames: int = 1,
        temporal_align_to_vae_latent: bool = False,
        vae_latent_cache_dir=None,
        vae_cache_settings=None,
        load_reward_targets=False,
    ):
        self.base_path = base_path
        self.metadata_path = metadata_path
        self.repeat = int(repeat)
        self.data_file_keys = tuple(data_file_keys)
        self.main_data_operator = main_data_operator
        self.special_operator_map = {} if special_operator_map is None else dict(special_operator_map)
        self.sample_indices = None if sample_indices is None else [int(index) for index in sample_indices]
        self.temporal_template_sampling = bool(temporal_template_sampling)
        self.temporal_num_frames = None if temporal_num_frames is None else int(temporal_num_frames)
        self.temporal_num_history_frames = int(temporal_num_history_frames)
        self.temporal_align_to_vae_latent = bool(temporal_align_to_vae_latent)
        self.vae_latent_cache_dir = None
        self.cached_actions = {}
        self.load_reward_targets = load_reward_targets
        self.reward_targets = {}
        self.event_annotations = {}
        self.direct_event_targets = False
        self.clarity_reviews = {}
        review_path = Path(base_path) / "annotations" / "clarity_review.json"
        if review_path.is_file():
            reviews = json.loads(review_path.read_text())
            if reviews["schema"] != "bwm-clarity-intervals-v1":
                raise ValueError("Unexpected clarity review format")
            for interval in reviews["intervals"]:
                if interval["source"] == "gt" and interval["kind"] == "clarity":
                    self.clarity_reviews.setdefault(interval["episode"], []).append(interval)
        if vae_latent_cache_dir:
            if sample_indices is not None:
                raise ValueError("Latent cache requires the original metadata row order")
            self.vae_latent_cache_dir = Path(vae_latent_cache_dir) / Path(metadata_path).stem
            manifest = json.loads((self.vae_latent_cache_dir / "manifest.json").read_text())
            if (manifest["metadata_sha256"] != metadata_digest(metadata_path)
                    or manifest["settings"] != vae_cache_settings
                    or manifest["source_fingerprint"] != source_fingerprint(metadata_path, base_path)):
                raise ValueError("VAE latent cache does not match this metadata/configuration")
        self.load_from_cache = False
        self.data = self._load_metadata(metadata_path)
        self._apply_sample_selection()
        print(f"Dataset size: {len(self.data)}, repeat: {self.repeat}, total: {len(self)}")

    def _load_metadata(self, metadata_path: str):
        if metadata_path.endswith(".json"):
            with open(metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)

        if metadata_path.endswith(".jsonl"):
            rows = []
            with open(metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    text = line.strip()
                    if text:
                        rows.append(json.loads(text))
            return rows

    def _apply_sample_selection(self):
        if self.sample_indices is None:
            return
        invalid = [index for index in self.sample_indices if index < 0 or index >= len(self.data)]
        if invalid:
            raise IndexError(f"Sample indices out of range: {invalid} (dataset size: {len(self.data)})")
        self.data = [self.data[index] for index in self.sample_indices]

    def __len__(self):
        return len(self.data) * self.repeat

    def __getitem__(self, data_id: int):
        row_index = int(data_id) % len(self.data)
        data = self.data[row_index].copy()
        if self.load_reward_targets:
            path = Path(self.base_path) / data["reward"]
            if path not in self.reward_targets:
                with np.load(path, allow_pickle=False) as annotation:
                    self.reward_targets[path] = tuple(
                        name.split("/", 1)[0] for name in annotation["target_ids"].tolist()
                    )
            data["reward_targets"] = self.reward_targets[path]
        temporal_info = self._build_temporal_sample_info(data)
        frame_indices = None if temporal_info is None else temporal_info.get("frame_indices")
        if temporal_info is not None:
            data.update(temporal_info)
        if self.vae_latent_cache_dir is not None:
            latent_cache_path = self.vae_latent_cache_dir / f"{row_index:06d}.pt"
            cached = torch.load(latent_cache_path, map_location="cpu", weights_only=True)
            if cached["frame_indices"] != frame_indices:
                raise ValueError("Cached VAE window differs from current temporal sampling")
            data["cached_vae_latents"] = cached
            data["vae_latent_cache_key"] = str(latent_cache_path)
        if getattr(self, "joint_target_root", None):
            from ..joint_supervision import select_joint_targets
            if frame_indices is None:
                raise ValueError("Joint supervision requires source frame indices")
            data["joint_targets"] = select_joint_targets(
                self.joint_target_root, data["task"], data["episode_index"],
                frame_indices[self.temporal_num_history_frames:],
            )
        if getattr(self, "gripper_mask_root", None):
            future = frame_indices[self.temporal_num_history_frames:]
            path = self.gripper_mask_root / Path(data["video"]).with_suffix(".npy")
            packed = np.load(path, mmap_mode="r", allow_pickle=False)[future]
            masks = np.unpackbits(packed, axis=1, count=240 * 320)
            data["gripper_mask"] = torch.from_numpy(masks.reshape(len(future), 240, 320))
        if self.direct_event_targets:
            from .event_targets import grouped_targets, read_targets, release_flow_mask
            if frame_indices is None:
                raise ValueError("Direct event supervision requires the sampled source frame indices")
            path = Path(self.base_path) / data["reward"]
            if path not in self.event_annotations:
                self.event_annotations[path] = read_targets(path)
            annotation = self.event_annotations[path]
            data["event_labels"] = torch.from_numpy(grouped_targets(annotation, frame_indices))
            from .event_targets import clarity_reference
            video = Path(data["video"])
            episode = video.parts[-3] + "__episode" + str(int(video.stem.split("_")[-1]))
            data["clarity_reference"] = torch.from_numpy(clarity_reference(
                annotation, frame_indices, self.clarity_reviews.get(episode, ())))
            if getattr(self, "local_flow_masks", None) is not None:
                if row_index not in self.local_flow_masks:
                    history_groups = 1 + (self.temporal_num_history_frames - 1) // 4
                    spatial_shape = cached["input_latents"].shape[-2:]
                    mask = release_flow_mask(annotation, frame_indices, history_groups, spatial_shape)
                    self.local_flow_masks[row_index] = torch.from_numpy(mask)
                data["local_flow_mask"] = self.local_flow_masks[row_index]
        source_data = data.copy()
        for key in self.data_file_keys:
            if key == "video" and self.vae_latent_cache_dir is not None:
                continue
            if key in self.special_operator_map:
                operator = self.special_operator_map[key]
                source_key = getattr(operator, "source_key", key)
                source = source_data[source_key] if source_key in source_data else source_data
                if key == "action" and self.vae_latent_cache_dir is not None:
                    # The cache has already verified that this window uses the same frame indices.
                    if row_index not in self.cached_actions:
                        self.cached_actions[row_index] = operator(
                            self._wrap_frame_range_metadata(data, source, frame_indices=frame_indices)
                        )
                    data[key] = self.cached_actions[row_index]
                else:
                    data[key] = operator(self._wrap_frame_range_metadata(data, source, frame_indices=frame_indices))
            elif key in data:
                data[key] = self.main_data_operator(
                    self._wrap_frame_range_metadata(data, data[key], frame_indices=frame_indices)
                )
        if getattr(self, "one_pass_history", False):
            start = data["temporal_future_start"]
            if start > 1:
                data["previous_window"] = self._one_pass_previous_window(self.data[row_index], start)
        elif getattr(self, "self_forcing_steps", 0):
            # Only the original first image and recorded actions enter prefix generation.
            raw = self.data[row_index]
            start = data["temporal_future_start"]
            stride = self.temporal_num_frames - self.temporal_num_history_frames
            length = 1 + 4 * ((int(raw["raw_length"]) - 1) // 4)
            prefix_end = min(length, 1 + ((start - 1 + stride - 1) // stride) * stride)
            data["rollout_first_frame"] = self.main_data_operator(
                self._wrap_frame_range_metadata(raw, raw["video"], frame_indices=[0]))
            data["rollout_actions"] = self.special_operator_map["action"](
                self._wrap_frame_range_metadata(raw, raw["action"], frame_indices=list(range(prefix_end))))
        return data

    def _one_pass_previous_window(self, row, start):
        from wan_video_action.rollout import previous_window_indices
        ids = previous_window_indices(start, self.temporal_num_frames, self.temporal_num_history_frames)
        prepared = getattr(self, "previous_cache", None)
        if prepared is not None:
            import hashlib
            token = hashlib.sha256(row["video"].encode()).hexdigest()
            source = self.previous_window_rows.get((row["video"], tuple(ids)))
            path = (self.vae_latent_cache_dir / f"{source:06d}.pt" if source is not None
                    else prepared / f"{token}-{start}.pt")
            cached = torch.load(path, map_location="cpu", weights_only=True)
            if cached["frame_indices"] != ids:
                raise ValueError("Prepared previous-window indices differ from the training window")
            if token not in self.episode_first_images:
                self.episode_first_images[token] = torch.load(prepared / f"{token}-anchor.pt", map_location="cpu", weights_only=True)
            if not hasattr(self, "previous_actions"):
                self.previous_actions = {}
            if (token,start) not in self.previous_actions:
                self.previous_actions[token,start] = self.special_operator_map["action"](
                    self._wrap_frame_range_metadata(row, row["action"], frame_indices=ids))
            return dict(action=self.previous_actions[token,start], anchor=self.episode_first_images[token],
                        precomputed_latents=cached["input_latents"], precomputed_history_latents=cached["history_latents"])
        source = self.previous_window_rows.get((row["video"], tuple(ids)))
        def read(key, indices, operator):
            path = row[key]
            return operator(self._wrap_frame_range_metadata(row, path, frame_indices=indices))
        item = {"action": read("action", ids, self.special_operator_map["action"])}
        if source is not None:
            cached = torch.load(self.vae_latent_cache_dir / f"{source:06d}.pt", map_location="cpu", weights_only=True)
            if cached["frame_indices"] != ids:
                raise ValueError("Previous-window latent cache indices do not match")
            item.update(precomputed_latents=cached["input_latents"], precomputed_history_latents=cached["history_latents"])
            if row["video"] not in self.episode_first_images:
                self.episode_first_images[row["video"]] = read("video", [0], self.main_data_operator)
            item["anchor"] = self.episode_first_images[row["video"]]
        else:
            item["input_video"] = read("video", ids, self.main_data_operator)
            item["anchor"] = item["input_video"][:, :, :1]
        return item

    def _resolve_frame_range(self, data: dict):
        start_frame = int(data.get("start_frame", 0))
        if data.get("end_frame") is not None:
            end_frame = int(data["end_frame"])
        elif data.get("length") is not None:
            end_frame = start_frame + int(data["length"]) - 1
        else:
            end_frame = start_frame
        return start_frame, end_frame

    def _build_temporal_sample_info(self, data):
        if not self.temporal_template_sampling or not isinstance(data, dict):
            return None

        num_frames = self.temporal_num_frames
        num_history_frames = self.temporal_num_history_frames
        if num_frames is None or num_frames <= 1:
            return None
        if num_history_frames <= 1 or num_history_frames >= num_frames:
            return None
        if (num_history_frames - 1) % 4 != 0:
            raise ValueError(
                "`num_history_frames - 1` must be divisible by 4 when history_template_sampling is enabled."
            )

        start_frame, end_frame = self._resolve_frame_range(data)
        future_len = int(num_frames - num_history_frames)
        lower = max(1, start_frame)
        upper = end_frame
        raw_length = data.get("raw_length")
        raw_end = None
        if raw_length is not None:
            raw_end = max(0, int(raw_length) - 1)
            if future_len > 0:
                upper = min(upper, raw_end - future_len + 1)
        elif future_len > 0:
            upper = min(upper, end_frame - future_len + 1)

        if self.temporal_align_to_vae_latent:
            aligned_upper = max(lower, upper)
            candidates = [
                frame_id for frame_id in range(lower, aligned_upper + 1)
                if (int(frame_id) - 1) % 4 == 0
            ]
            if not candidates:
                raise ValueError(
                    f"No valid temporal future start found for range [{lower}, {aligned_upper}]"
                )
            future_start = candidates[0]
        else:
            future_start = lower

        history_indices = [0]
        history_tail_start = future_start - (num_history_frames - 1)
        history_indices.extend(
            max(0, history_tail_start + offset) for offset in range(num_history_frames - 1)
        )

        future_indices = [future_start + offset for offset in range(future_len)]
        if raw_end is not None:
            future_indices = [min(frame_id, raw_end) for frame_id in future_indices]
        else:
            future_indices = [min(frame_id, end_frame) for frame_id in future_indices]
        return {
            "frame_indices": list(history_indices + future_indices),
            "temporal_future_start": int(future_start),
        }

    def _wrap_frame_range_metadata(self, data, payload, frame_indices=None):
        if not isinstance(data, dict):
            return payload

        start_frame, end_frame = self._resolve_frame_range(data)

        def wrap_item(item):
            if isinstance(item, str):
                wrapped = {"data": item, "start_frame": start_frame, "end_frame": end_frame}
                if frame_indices is not None:
                    wrapped["frame_indices"] = frame_indices
                return wrapped
            if isinstance(item, dict):
                wrapped = item.copy()
                wrapped["start_frame"] = start_frame
                wrapped["end_frame"] = end_frame
                if frame_indices is not None:
                    wrapped["frame_indices"] = frame_indices
                return wrapped
            return item

        if isinstance(payload, (list, tuple)):
            return [wrap_item(item) for item in payload]
        return wrap_item(payload)


def build_robotwin_train_dataset(args, metadata_path=None, repeat=None) -> RoboTwinUnifiedDataset:
    keys = tuple(args.data_keys)

    special_operator_map = {}
    if args.modes["text"] != "none":
        for key in ("prompt_emb", "negative_prompt_emb"):
            if key in keys:
                special_operator_map[key] = ResolvePromptEmbPath(base_path=args.dataset_base_path)

    if "action" in keys:
        if not args.action_type:
            raise ValueError("`action_type` is required when loading action data.")
        special_operator_map["action"] = LoadCobotAction(
            base_path=args.dataset_base_path,
            action_type=args.action_type,
            stat=load_action_stats(args.action_stat_path),
            num_frames=args.num_frames,
            time_division_factor=args.time_division_factor,
            time_division_remainder=args.time_division_remainder,
            projected_action_condition=getattr(args, "projected_action_condition", False),
        )
    if "stage2_eef" in keys:
        special_operator_map["stage2_eef"] = LoadRawEEF(
            base_path=args.dataset_base_path,
            stat=load_action_stats(args.action_stat_path),
            num_frames=args.num_frames,
            time_division_factor=args.time_division_factor,
            time_division_remainder=args.time_division_remainder,
        )

    dataset = RoboTwinUnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=metadata_path or args.dataset_metadata_path,
        repeat=args.dataset_repeat if repeat is None else repeat,
        data_file_keys=tuple(keys),
        main_data_operator=create_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=args.spatial_division_factor,
            width_division_factor=args.spatial_division_factor,
            num_frames=args.num_frames,
            time_division_factor=args.time_division_factor,
            time_division_remainder=args.time_division_remainder,
            resize_mode=args.resize_mode,
        ),
        special_operator_map=special_operator_map,
        temporal_template_sampling=bool(args.history_template_sampling),
        temporal_num_frames=int(args.num_frames),
        temporal_num_history_frames=int(args.num_history_frames),
        temporal_align_to_vae_latent=(args.modes["vae"] == "emb"),
        vae_latent_cache_dir=getattr(args, "vae_latent_cache_dir", None),
        load_reward_targets=bool(getattr(args, "stage2_reward_path", None) and args.stage2_loss_weight),
        vae_cache_settings=cache_settings(args) if getattr(args, "vae_latent_cache_dir", None) else None,
    )
    if getattr(args, "joint_loss_weight", 0):
        if not args.joint_target_root:
            raise ValueError("Joint supervision requires projected targets")
        dataset.joint_target_root = args.joint_target_root
    if getattr(args, "gripper_geometry_weight", 0):
        dataset.gripper_mask_root = Path(args.gripper_mask_root)
    dataset.direct_event_targets = dataset.load_reward_targets and getattr(args, "reward_supervision", "annotation") == "annotation"
    if getattr(args, "local_flow_weight", 0.0):
        if not dataset.direct_event_targets or dataset.vae_latent_cache_dir is None:
            raise ValueError("Local flow requires direct event annotation and the VAE cache")
        if getattr(args, "local_flow_mode", "release") == "release":
            dataset.local_flow_masks = {}
    dataset.self_forcing_steps = getattr(args, "self_forcing_steps", 0)
    dataset.one_pass_history = getattr(args, "one_pass_history", False)
    if dataset.one_pass_history:
        dataset.episode_first_images = {}
        dataset.previous_window_rows = {}
        if dataset.vae_latent_cache_dir is not None:
            for index, row in enumerate(dataset.data):
                info = dataset._build_temporal_sample_info(row)
                dataset.previous_window_rows[row["video"], tuple(info["frame_indices"])] = index
            candidate = dataset.vae_latent_cache_dir / "one_pass_prior_v1"
            mark = candidate / "manifest.json"
            if mark.is_file() and json.loads(mark.read_text())["source_manifest_sha256"] == metadata_digest(dataset.vae_latent_cache_dir / "manifest.json"):
                dataset.previous_cache = candidate
    return dataset


def build_robotwin_infer_dataset(args) -> RoboTwinUnifiedDataset:
    special_operator_map = {}
    if "action" in args.data_keys:
        special_operator_map["action"] = LoadCobotAction(
            base_path=args.dataset_base_path,
            action_type=args.action_type,
            stat=load_action_stats(args.action_stat_path),
            num_frames=None,
            align_num_frames=False,
            time_division_factor=args.time_division_factor,
            time_division_remainder=args.time_division_remainder,
            projected_action_condition=getattr(args, "projected_action_condition", False),
        )

    return RoboTwinUnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=1,
        data_file_keys=args.data_keys,
        main_data_operator=create_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=args.spatial_division_factor,
            width_division_factor=args.spatial_division_factor,
            num_frames=1,
            time_division_factor=args.time_division_factor,
            time_division_remainder=args.time_division_remainder,
            resize_mode=args.resize_mode,
        ),
        special_operator_map=special_operator_map,
    )


TRAIN_DATASET_BUILDERS = {
    "robotwin": build_robotwin_train_dataset,
}

INFER_DATASET_BUILDERS = {
    "robotwin": build_robotwin_infer_dataset,
}


def build_train_dataset(args, metadata_path=None, repeat=None) -> RoboTwinUnifiedDataset:
    return TRAIN_DATASET_BUILDERS[args.dataset_name](args, metadata_path=metadata_path, repeat=repeat)


def build_infer_dataset(args) -> RoboTwinUnifiedDataset:
    return INFER_DATASET_BUILDERS[args.dataset_name](args)
