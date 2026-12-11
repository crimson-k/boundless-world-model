#!/usr/bin/env python3
"""Convert raw RoboTwin episodes into the flat BWM raw-video training format.

The output contains:

  metadata.jsonl                         BWM training manifest (compatibility name)
  metadata_train.jsonl                   BWM training manifest
  metadata_test.jsonl                    BWM test manifest
  stat.json                              14-D EEF normalization statistics
  data/<task>/<subset>/episode_*.parquet Parquets with observation.state
  videos/<task>/<subset>/episode_*.mp4   symlinks or resized copies of source videos

Use the output with `model.modes.vae: raw` and `action_type: eef_abs`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm


DEFAULT_SOURCE = Path("/data1/common_data/RoboTwin2.0_640_480/dataset")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "converted_dataset_bwm"
FORMAT_VERSION = b"1"
STATE_DIM = 14
DEFAULT_NUM_FRAMES = 81
DEFAULT_NUM_HISTORY_FRAMES = 9
DEFAULT_TRAIN_EPISODES_PER_TASK = 40
DEFAULT_TEST_EPISODES_PER_TASK = 10


def episode_index(path: Path) -> int:
    try:
        return int(path.stem.removeprefix("episode"))
    except ValueError as exc:
        raise ValueError(f"Cannot parse episode index from {path}") from exc


def quaternion_wxyz_to_euler_xyz(quaternion: np.ndarray) -> np.ndarray:
    """Convert normalized or unnormalized [w, x, y, z] quaternions to XYZ RPY."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = quaternion.T
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if np.any(norm == 0):
        raise ValueError("Encountered a zero-norm end-effector quaternion.")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.where(
        np.abs(sin_pitch) >= 1.0,
        np.sign(sin_pitch) * (math.pi / 2.0),
        np.arcsin(sin_pitch),
    )
    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    return np.stack([roll, pitch, yaw], axis=-1)


def read_eef_telemetry(hdf5_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read native RoboTwin wrist XYZ/WXYZ and commanded gripper values.

    RoboTwin has already applied the end-effector frame convention in HDF5.
    Keep those quaternions unchanged for reward annotations. The HDF5 gripper
    fields describe setpoints; physically measured aperture is separate.
    """
    poses = []
    commands = []
    with h5py.File(hdf5_path, "r") as handle:
        expected_length = int(handle["joint_action/vector"].shape[0])
        for arm in ("left", "right"):
            pose = np.asarray(handle[f"endpose/{arm}_endpose"], dtype=np.float64)
            command = np.asarray(handle[f"endpose/{arm}_gripper"], dtype=np.float64).reshape(-1)
            if pose.shape != (expected_length, 7):
                raise ValueError(
                    f"{hdf5_path}: expected endpose/{arm}_endpose shape "
                    f"({expected_length}, 7), got {pose.shape}"
                )
            if command.shape != (expected_length,):
                raise ValueError(
                    f"{hdf5_path}: expected endpose/{arm}_gripper shape "
                    f"({expected_length},), got {command.shape}"
                )
            if not np.isfinite(pose).all() or not np.isfinite(command).all():
                raise ValueError(f"{hdf5_path}: non-finite end-effector telemetry for {arm}")
            poses.append(pose)
            commands.append(command)
    return np.stack(poses, axis=1), np.stack(commands, axis=1)


def read_eef_state(hdf5_path: Path) -> np.ndarray:
    """Return [left xyz/rpy/command, right xyz/rpy/command] with shape (T, 14)."""
    wrist, command = read_eef_telemetry(hdf5_path)
    euler = quaternion_wxyz_to_euler_xyz(wrist[..., 3:].reshape(-1, 4))
    state = np.concatenate(
        (wrist[..., :3], euler.reshape(wrist.shape[0], 2, 3), command[..., None]),
        axis=-1,
    ).reshape(-1, STATE_DIM).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError(f"{hdf5_path}: invalid converted EEF state content")
    return state


def read_prompt(instruction_path: Path) -> str:
    with instruction_path.open("r", encoding="utf-8") as handle:
        instructions = json.load(handle)
    seen = instructions.get("seen")
    if not isinstance(seen, list) or not seen or not isinstance(seen[0], str):
        raise ValueError(f"{instruction_path}: expected a non-empty string list at 'seen'")
    return seen[0]


def collect_episodes(
    source: Path,
    subset: str,
    selected_tasks: set[str] | None,
) -> list[tuple[str, int, Path, Path, Path]]:
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {source}")

    episodes = []
    for task_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        if selected_tasks is not None and task_dir.name not in selected_tasks:
            continue
        run_dir = task_dir / subset
        data_dir = run_dir / "data"
        if not data_dir.is_dir():
            continue
        hdf5_paths = sorted(data_dir.glob("episode*.hdf5"), key=episode_index)
        for hdf5_path in hdf5_paths:
            index = episode_index(hdf5_path)
            video_path = run_dir / "video" / f"episode{index}.mp4"
            instruction_path = run_dir / "instructions" / f"episode{index}.json"
            if not video_path.is_file():
                raise FileNotFoundError(f"Missing video paired with {hdf5_path}: {video_path}")
            if not instruction_path.is_file():
                raise FileNotFoundError(
                    f"Missing instruction paired with {hdf5_path}: {instruction_path}"
                )
            episodes.append(
                (task_dir.name, index, hdf5_path, video_path, instruction_path)
            )

    if selected_tasks is not None:
        found_tasks = {episode[0] for episode in episodes}
        missing_tasks = sorted(selected_tasks - found_tasks)
        if missing_tasks:
            raise ValueError(f"Requested tasks not found: {missing_tasks}")
    if not episodes:
        raise RuntimeError(f"No paired RoboTwin episodes found under {source}")
    return episodes


def output_paths(
    output: Path,
    task: str,
    subset: str,
    source_episode_index: int,
) -> tuple[Path, Path]:
    filename = f"episode_{source_episode_index:06d}"
    parquet_path = output / "data" / task / subset / f"{filename}.parquet"
    video_path = output / "videos" / task / subset / f"{filename}.mp4"
    return parquet_path, video_path


def write_parquet(
    path: Path,
    state: np.ndarray,
    global_episode_index: int,
    source_hdf5: Path,
    overwrite: bool,
) -> None:
    source_value = str(source_hdf5.resolve()).encode()
    if path.exists() and not overwrite:
        parquet = pq.ParquetFile(path)
        metadata = parquet.schema_arrow.metadata or {}
        reusable = (
            parquet.metadata.num_rows == len(state)
            and "observation.state" in parquet.schema_arrow.names
            and metadata.get(b"bwm_format_version") == FORMAT_VERSION
            and metadata.get(b"source_hdf5") == source_value
        )
        if reusable:
            return
        raise FileExistsError(
            f"Existing Parquet is not a matching resumable output: {path}. "
            "Use --overwrite to replace it."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    state_type = pa.list_(pa.float32(), STATE_DIM)
    table = pa.table(
        {
            "observation.state": pa.array(state.tolist(), type=state_type),
            "frame_index": np.arange(len(state), dtype=np.int64),
            "episode_index": np.full(
                len(state), global_episode_index, dtype=np.int64
            ),
        }
    )
    table = table.replace_schema_metadata(
        {
            b"bwm_format_version": FORMAT_VERSION,
            b"source_hdf5": source_value,
        }
    )
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    temporary.unlink(missing_ok=True)
    try:
        pq.write_table(table, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_video_symlink(source: Path, destination: Path, overwrite: bool) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        if not overwrite:
            raise FileExistsError(
                f"Symlink points to a different source: {destination}. "
                "Use --overwrite to replace it."
            )
        destination.unlink()
    elif destination.exists():
        if not overwrite:
            raise FileExistsError(
                f"Video destination already exists and is not a symlink: {destination}"
            )
        if not destination.is_file():
            raise FileExistsError(f"Refusing to replace non-file path: {destination}")
        destination.unlink()
    os.symlink(source, destination)


def write_resized_video(
    source: Path,
    destination: Path,
    width: int,
    height: int,
    overwrite: bool,
) -> None:
    if destination.exists() or destination.is_symlink():
        if not overwrite:
            raise FileExistsError(
                f"Video destination already exists: {destination}. Use --overwrite to replace it."
            )
        if destination.is_dir():
            raise FileExistsError(f"Refusing to replace directory: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.stem}.tmp{destination.suffix}")
    temporary.unlink(missing_ok=True)
    frame_count = 0
    reader = imageio.get_reader(str(source))
    try:
        fps = reader.get_meta_data().get("fps") or 30
        writer = imageio.get_writer(
            str(temporary),
            fps=float(fps),
            codec="libx264",
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        try:
            for frame in reader:
                resized = Image.fromarray(frame).resize(
                    (width, height), Image.Resampling.LANCZOS
                )
                writer.append_data(np.asarray(resized))
                frame_count += 1
        finally:
            writer.close()
    finally:
        reader.close()

    if frame_count == 0:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Source video contains no frames: {source}")

    temporary.replace(destination)
    print(
        f"  resized {source.name}: {frame_count} frames -> {width}x{height}",
        flush=True,
    )


def action_stats(states: list[np.ndarray]) -> dict:
    state = np.concatenate(states, axis=0).astype(np.float64)
    stats = {
        "shape": [STATE_DIM],
        "min": np.min(state, axis=0).tolist(),
        "max": np.max(state, axis=0).tolist(),
        "p01": np.percentile(state, 1, axis=0).tolist(),
        "p99": np.percentile(state, 99, axis=0).tolist(),
        "mean": np.mean(state, axis=0).tolist(),
        "std": np.std(state, axis=0).tolist(),
    }
    # LoadCobotAction resolves eef_abs to its internal state_pose name first.
    return {"state_pose": stats}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def temporal_window_starts(
    length: int,
    num_frames: int,
    num_history_frames: int,
    stride: int,
) -> list[int]:
    """Return deterministic future starts for full-length training windows."""
    future_frames = num_frames - num_history_frames
    last_start = int(length) - future_frames
    if last_start < 1:
        return []

    starts = list(range(1, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def split_episodes_by_task(
    episodes: list[tuple[str, int, Path, Path, Path]],
    train_count: int,
    test_count: int,
) -> dict[str, list[tuple[str, int, Path, Path, Path]]]:
    """Select the first train_count and last test_count episodes per task."""
    episodes_by_task = {}
    for episode in episodes:
        episodes_by_task.setdefault(episode[0], []).append(episode)

    splits = {"train": [], "test": []}
    required_count = train_count + test_count
    for task, task_episodes in episodes_by_task.items():
        if len(task_episodes) < required_count:
            raise ValueError(
                f"Task {task!r} has {len(task_episodes)} episodes, but the requested "
                f"split requires at least {required_count} ({train_count} train + "
                f"{test_count} test)."
            )
        splits["train"].extend(task_episodes[:train_count])
        splits["test"].extend(task_episodes[-test_count:])
    return splits


def convert(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    output = args.output.resolve()
    selected_tasks = None if args.task is None else set(args.task)
    episodes = collect_episodes(source, args.subset, selected_tasks)
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    split_episodes = split_episodes_by_task(
        episodes,
        train_count=args.train_episodes_per_task,
        test_count=args.test_episodes_per_task,
    )
    selected_episodes = [
        (split, episode)
        for split in ("train", "test")
        for episode in split_episodes[split]
    ]
    output.mkdir(parents=True, exist_ok=True)

    records = {"train": [], "test": []}
    train_states = []
    skipped_short = {"train": 0, "test": 0}
    for global_index, (split, episode) in enumerate(
        tqdm(selected_episodes, desc="Converting episodes", unit="episode")
    ):
        task, source_index, hdf5_path, source_video, instruction_path = episode
        state = read_eef_state(hdf5_path)
        prompt = read_prompt(instruction_path)
        parquet_path, video_path = output_paths(
            output, task, args.subset, source_index
        )
        write_parquet(
            parquet_path,
            state,
            global_index,
            hdf5_path,
            overwrite=args.overwrite,
        )
        if args.video_width is None:
            ensure_video_symlink(source_video, video_path, overwrite=args.overwrite)
        else:
            write_resized_video(
                source_video,
                video_path,
                width=args.video_width,
                height=args.video_height,
                overwrite=args.overwrite,
            )

        length = len(state)
        window_starts = temporal_window_starts(
            length,
            num_frames=args.num_frames,
            num_history_frames=args.num_history_frames,
            stride=args.window_stride,
        )
        if not window_starts:
            skipped_short[split] += 1
        for window_index, future_start in enumerate(window_starts):
            records[split].append(
                {
                    "episode_index": global_index,
                    "source_episode_index": source_index,
                    "window_index": window_index,
                    "task": task,
                    "split": split,
                    "prompt": prompt,
                    "video": video_path.relative_to(output).as_posix(),
                    "action": parquet_path.relative_to(output).as_posix(),
                    # The dataset sampler interprets start_frame as the first
                    # future frame and prepends frame 0 plus recent history.
                    "start_frame": future_start,
                    "end_frame": length - 1,
                    "length": length,
                    "raw_length": length,
                }
            )
        if split == "train":
            train_states.append(state)

    manifest_text = {
        split: "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records[split]
        )
        for split in ("train", "test")
    }
    atomic_write_text(output / "metadata_train.jsonl", manifest_text["train"])
    atomic_write_text(output / "metadata_test.jsonl", manifest_text["test"])
    # Keep the historical path usable by existing training launch scripts.
    atomic_write_text(output / "metadata.jsonl", manifest_text["train"])
    atomic_write_text(
        output / "stat.json",
        json.dumps(action_stats(train_states), indent=2) + "\n",
    )
    print(f"Converted {len(selected_episodes)} episodes at {output}")
    for split in ("train", "test"):
        print(
            f"  {split}: {len(split_episodes[split])} episodes, "
            f"{len(records[split])} windows, {output / f'metadata_{split}.jsonl'}"
        )
        if skipped_short[split]:
            print(f"    skipped short episodes: {skipped_short[split]}")
    print(f"  training alias: {output / 'metadata.jsonl'}")
    print(f"  train stats:    {output / 'stat.json'}")
    print("  training: set model.modes.vae=raw and action_type=eef_abs")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert RoboTwin 2.0 data to the BWM raw-video input format."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subset", default="aloha-agilex_clean_50")
    parser.add_argument(
        "--task",
        action="append",
        help="Convert only this task; repeat the option for multiple tasks.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        help="Limit the globally sorted source list before splitting, primarily for validation.",
    )
    parser.add_argument(
        "--train-episodes-per-task",
        type=int,
        default=DEFAULT_TRAIN_EPISODES_PER_TASK,
        help="Take this many leading episodes from each task for training.",
    )
    parser.add_argument(
        "--test-episodes-per-task",
        type=int,
        default=DEFAULT_TEST_EPISODES_PER_TASK,
        help="Take this many trailing episodes from each task for testing.",
    )
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    parser.add_argument(
        "--num-history-frames",
        type=int,
        default=DEFAULT_NUM_HISTORY_FRAMES,
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        help="Future-frame stride between windows; defaults to num_frames - num_history_frames.",
    )
    parser.add_argument(
        "--video-width",
        type=int,
        help="Write resized MP4 files at this width instead of creating source symlinks.",
    )
    parser.add_argument(
        "--video-height",
        type=int,
        help="Write resized MP4 files at this height instead of creating source symlinks.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace conflicting generated Parquets or video symlinks.",
    )
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    if args.train_episodes_per_task <= 0:
        parser.error("--train-episodes-per-task must be positive")
    if args.test_episodes_per_task <= 0:
        parser.error("--test-episodes-per-task must be positive")
    if not 1 <= args.num_history_frames < args.num_frames:
        parser.error("require 1 <= --num-history-frames < --num-frames")
    if (args.num_history_frames - 1) % 4 != 0:
        parser.error("--num-history-frames - 1 must be divisible by 4")
    if args.window_stride is None:
        args.window_stride = args.num_frames - args.num_history_frames
    if args.window_stride <= 0:
        parser.error("--window-stride must be positive")
    if (args.video_width is None) != (args.video_height is None):
        parser.error("--video-width and --video-height must be provided together")
    if args.video_width is not None and (args.video_width <= 0 or args.video_height <= 0):
        parser.error("--video-width and --video-height must be positive")
    convert(args)


if __name__ == "__main__":
    main()
