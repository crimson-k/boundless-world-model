"""Fit the optional VolumeReader appearance readout on reviewed generated video clips."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video import WanVideoPipeline
from wan_video_action.pick_place_event_reward_320 import PickPlaceEventReward
from wan_video_action.stage2_reward import LatentRewardModel, OBJECT_SLOTS


def read_generated_clip(path, panels):
    bin_dir = Path(sys.executable).parent
    streams = json.loads(subprocess.check_output([
        str(bin_dir / "ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(path)
    ]))["streams"]
    width, height = (streams[0][k] for k in ("width", "height"))
    if len(streams) != 1 or width * 3 != height * 4 * panels:
        raise ValueError(f"Expected paired GT/generated video, got {width}×{height}: {path}")
    frames = subprocess.check_output([
        str(bin_dir / "ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path),
        "-vf", f"crop={width//panels}:{height}:{width-width//panels}:0,scale=320:240",
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    return np.frombuffer(frames, np.uint8).reshape(-1, 240, 320, 3)


def group_labels(row, n_frames):
    """Use reviewed intervals only. Unknown attributes stay masked."""
    labels = np.full((1 + (n_frames - 1) // 4, 2), -1, dtype=np.int64)
    for group in range(1, len(labels)):
        first = row["first_frame"] + 4 * (group - 1) + 1
        last = first + 3
        for begin, end, shape, texture in row["intervals"]:
            if (begin <= first and last <= end) or (begin == end and first <= begin <= last):
                labels[group] = [shape, texture]
                break
    return torch.from_numpy(labels)


@torch.no_grad()
def features_for_clip(model, vae, row, annotated_dir):
    frames = read_generated_clip(annotated_dir / row["file"], row.get("panels", 2))
    n_frames = min(len(frames), row["last_frame"] - row["first_frame"] + 1)
    labels = group_labels(row, n_frames)
    n = 1 + 4 * (len(labels) - 1)
    video = torch.from_numpy(frames[:n].copy()).to(device="cuda", dtype=torch.bfloat16)
    video = video.permute(3, 0, 1, 2).unsqueeze(0) / 127.5 - 1
    latents = vae.encode(video, device="cuda", tiled=False)
    if latents.shape[2] != len(labels):
        raise ValueError(f"Latent frames differ from annotations: {row['file']}")
    slot = OBJECT_SLOTS.index(row["object"])
    features = model.visual_quality_features(latents)[0, :, slot]
    used = (labels >= 0).any(-1)
    return features[used].detach(), labels[used].cuda(), torch.where(used)[0].tolist()


def report(logits, labels):
    results = {}
    for index, name in enumerate(("shape", "texture")):
        mask = labels[:, index] >= 0
        truth = labels[mask, index].bool()
        pred = logits[mask, index].sigmoid() >= 0.5
        pos, neg = int(truth.sum()), int((~truth).sum())
        missed, false = int((~truth & pred).sum()), int((truth & ~pred).sum())
        results[name] = dict(
            n_clear=pos, n_degraded=neg,
            false_negatives=missed, false_positives=false,
            fn_rate=missed / neg if neg else None,
            fp_rate=false / pos if pos else None,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    torch.manual_seed(20261204)
    torch.set_num_threads(2)
    rows = json.loads(args.annotations.read_text())
    splits = {}
    for row in rows:
        if splits.setdefault(row["episode"], row["split"]) != row["split"]:
            raise ValueError("One trajectory appears in both splits")
    bundle = torch.load(args.bundle, weights_only=True, map_location="cpu")
    original = LatentRewardModel.from_bundle(args.bundle).cuda()
    model = PickPlaceEventReward(bundle["reader_type"], visual_quality=True).cuda()
    model.reader.load_state_dict(bundle["state"])
    model.reader.eval().requires_grad_(False)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=str(args.vae))], tokenizer_config=None,
    )
    pipe.vae.eval().requires_grad_(False)
    sets = {"train": [], "validation": []}
    for row in rows:
        x, y, groups = features_for_clip(model, pipe.vae, row, args.annotations.parent)
        if len(y):
            sets[row["split"]].append((x, y, row, groups))
        print(row["file"],row["split"],len(y),flush=True)
    del pipe
    train_x, train_y = (torch.cat(values) for values in zip(*[(x,y) for x,y,_,_ in sets["train"]]))
    validation_x, validation_y = (torch.cat(values) for values in zip(*[(x,y) for x,y,_,_ in sets["validation"]]))
    head = model.visual_quality_head
    clear = (train_y == 1).sum(0)
    degraded = (train_y == 0).sum(0)
    if (clear == 0).any() or (degraded == 0).any():
        raise ValueError("Both labels are required for each visual quality attribute")
    weights = torch.where(train_y == 1, 0.5 / clear, 0.5 / degraded)
    weights = weights * (train_y >= 0)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0006, weight_decay=0.08)
    for _ in range(args.epochs):
        loss = (F.binary_cross_entropy_with_logits(
            head(train_x), train_y.clamp_min(0).float(), reduction="none"
        ) * weights).sum() / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        metrics = {
            "train": report(head(train_x), train_y),
            "validation": report(head(validation_x), validation_y),
            "train_clips": len(sets["train"]),
            "validation_clips": len(sets["validation"]),
            "validation_by_object": {
                name: report(
                    torch.cat([head(x) for x,y,row,_ in sets["validation"] if row["object"] == name]),
                    torch.cat([y for _,y,row,_ in sets["validation"] if row["object"] == name]),
                )
                for name in sorted({row["object"] for _,_,row,_ in sets["validation"]})
            },
            "threshold": 0.5,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    bundle["visual_quality_head"] = head.cpu().state_dict()
    bundle["visual_quality_labels"] = ("shape_intact", "texture_identifiable")
    temp = args.output.with_suffix(".partial")
    torch.save(bundle, temp)
    loaded = LatentRewardModel.from_bundle(temp).cuda()
    probe = torch.zeros((1,48,3,15,20), device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(loaded(probe), original(probe), atol=0, rtol=0)
        assert loaded.visual_quality_logits(probe).shape == (1,3,6,2)
    temp.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics),flush=True)


if __name__ == "__main__":
    main()
