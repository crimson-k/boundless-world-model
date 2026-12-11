"""Use BWM's own action normalization, history layout, and grouped GT events."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import wan_parser
from wan_video_action.data import build_train_dataset
from wan_video_action.data.event_targets import grouped_targets, read_targets
from wan_video_action.future_event_predictor import FutureEventPredictor, OBJECT_EVENTS
from wan_video_action.parsers import merge_yaml_and_args, resolve_data_keys
from wan_video_action.stage2_reward import OBJECT_SLOTS

DEVICE = "cuda"
EVENTS = ("lift", "transport", "attached", "object_stability", "gripper_open")
N_OBJECT = len(OBJECT_SLOTS)


def episode_id(row):
    return row["video"]


def load_split(bwm_args, split, test_ids):
    path = Path(bwm_args.dataset_base_path) / f"metadata_{split}.jsonl"
    dataset = build_train_dataset(bwm_args, metadata_path=str(path), repeat=1)
    data, annotation, seen = [], {}, set()
    for index, row in enumerate(dataset.data):
        sample = dataset[index]
        cache = sample["cached_vae_latents"]
        # The Wan VAE is causal. A past token has never encoded any of the target groups.
        anchor = cache["history_latents"][0, :, :1]
        latent = torch.cat((cache["history_latents"][0], cache["input_latents"][0, :, 3:]), dim=1)
        indices = np.asarray(cache["frame_indices"])
        if row["video"] not in annotation:
            annotation[row["video"]] = read_targets(Path(bwm_args.dataset_base_path) / row["reward"])
        targets = grouped_targets(annotation[row["video"]], indices)
        present = torch.zeros(N_OBJECT, dtype=torch.bool)
        present[annotation[row["video"]][-1]] = True
        eid = episode_id(row)
        actions = torch.as_tensor(sample["action"])[0].float()
        assert latent.shape == (48, 21, 15, 20) and indices.shape == (81,) and actions.shape == (81, 14)
        for g in range(18):
            first = 9 + 4 * g
            future = indices[first:first + 4]
            if future[0] < 1 or (future[0] - 1) % 4 or not np.all(np.diff(future) == 1):
                continue
            key = (eid, int(future[0]))
            if key in seen:
                continue
            actual = np.r_[indices[0], indices[first - 8:first]]
            assert actual.tolist() == [0] + [max(0, t) for t in range(int(future[0]) - 8, int(future[0]))]
            seen.add(key)
            history = torch.cat((anchor, latent[:, g + 1:g + 3]), dim=1)
            command = torch.cat((actions[:1], actions[first - 8:first + 4]))
            dest = "train" if split == "train" else ("test" if eid in test_ids else "val")
            data.append((history, command, torch.from_numpy(targets[g + 3]), present,
                         row["trajectory_kind"] != "clean", dest, eid, int(future[0]), g == 0))
        if (index + 1) % 300 == 0:
            print(f"loaded {split} rows {index + 1}/{len(dataset)}", flush=True)
    out = {}
    for dest in ("train",) if split == "train" else ("val", "test"):
        cols = list(zip(*(row for row in data if row[5] == dest)))
        history, command, target, present = [torch.stack(t).to(DEVICE) for t in cols[:4]]
        out[dest] = {
            "history": history.to(torch.bfloat16), "action": command, "object": target[:, :-2].reshape(-1, N_OBJECT, 5),
            "aperture": target[:, -2:], "present": present, "perturbed": torch.as_tensor(cols[4], device=DEVICE),
            "episodes": tuple(cols[6]), "first": torch.as_tensor(cols[7], device=DEVICE),
            "exact_history_layout": torch.as_tensor(cols[8], device=DEVICE),
        }
        print(dest, "episodes", len(set(cols[6])), "unique groups", len(cols[6]), flush=True)
    return out


def loss_and_predictions(net, data, idx, train=False):
    history = data["history"][idx] if net.use_vision else None
    if train and history is not None:
        # A small perturbation to past latent features, as generated histories may be imperfect.
        scale = torch.rand(len(idx), 1, 1, 1, 1, device=DEVICE) * .12
        noised = history[:, :, 1:] + torch.randn_like(history[:, :, 1:]) * scale
        history = torch.cat((history[:, :, :1], noised.to(history.dtype)), dim=2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        obj, grip, present = net(history, data["action"][idx])
    obj, grip, present = obj.float(), grip.float(), present.float()
    mask = data["present"][idx]
    obj_loss = F.binary_cross_entropy_with_logits(obj[mask], data["object"][idx][mask])
    grip_loss = F.binary_cross_entropy_with_logits(grip, data["aperture"][idx])
    present_loss = F.binary_cross_entropy_with_logits(present, mask.float())
    return obj_loss + .5 * grip_loss + .2 * present_loss, (obj.sigmoid(), grip.sigmoid(), present.sigmoid())


def merge_sides(x):
    return torch.stack((x[..., 0], x[..., 1], x[..., 2:4].amax(-1), x[..., 4]), dim=-1)


@torch.no_grad()
def score(net, d):
    net.eval()
    losses, preds = [], []
    for idx in torch.arange(len(d["action"]), device=DEVICE).split(256):
        loss, p = loss_and_predictions(net, d, idx)
        losses.append(float(loss) * len(idx))
        preds.append(p)
    obj, grip, present = (torch.cat(p) for p in zip(*preds))
    truth, pred = merge_sides(d["object"]).bool(), merge_sides(obj) >= .5
    aperture = d["aperture"].bool()
    open_pred, mask = grip >= .5, d["present"]
    result = {"loss": sum(losses) / len(obj)}
    entire = torch.ones(len(obj), dtype=torch.bool, device=DEVICE)
    for label, keep in (("all", entire), ("clean", ~d["perturbed"]), ("perturbed", d["perturbed"]),
                        ("real_chunk_starts", d["exact_history_layout"]), ("first_group", d["first"] == 1)):
        if not keep.any():
            continue
        m = mask & keep[:, None]
        y_absent = mask ^ (present >= .5)
        y = [truth[..., i][m] for i in range(4)] + [aperture[keep].flatten()]
        yhat = [pred[..., i][m] for i in range(4)] + [open_pred[keep].flatten()]
        metrics = {}
        for name, yt, yp in zip(EVENTS, y, yhat):
            tp = (yt & yp).sum().item()
            positives = yt.sum().item()
            reported = yp.sum().item()
            metrics[name] = {"accuracy": float((yt == yp).float().mean()),
                             "recall": tp / max(1, positives), "f1": 2 * tp / max(1, positives + reported),
                             "positives": positives}
        exact = (((truth == pred) | ~mask[:, :, None]).all((1, 2)) & (aperture == open_pred).all(1))
        result[label] = {"groups": int(keep.sum()), "presence_exact": float((~y_absent.any(1))[keep].float().mean()),
                         "exact": float(exact[keep].float().mean()), "metrics": metrics}
    return result


def fit(args, sets, use_vision):
    net = FutureEventPredictor(use_vision=use_vision).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, weight_decay=.025, fused=True)
    name = "vision_action" if use_vision else "action_only"
    epochs = args.epochs if use_vision else min(args.epochs, 20)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.000045)
    best, stale = None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        tr = sets["train"]
        for i in torch.randperm(len(tr["action"]), device=DEVICE).split(args.batch_size):
            loss, _ = loss_and_predictions(net, tr, i, train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        scheduler.step()
        val = score(net, sets["val"])
        print(json.dumps(dict(model=name, epoch=epoch, val_loss=val["loss"], val_exact=val["all"]["exact"],
                              val_event_f1={k: v["f1"] for k,v in val["all"]["metrics"].items()})), flush=True)
        if best is None or val["loss"] < best[0] - .0001:
            best = (val["loss"], epoch, copy.deepcopy(net.state_dict()), val)
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    net.load_state_dict(best[2])
    bundle = dict(architecture="future_event_predictor_v1", use_vision=use_vision, model=net.cpu().state_dict(),
                  object_slots=list(OBJECT_SLOTS), object_events=list(OBJECT_EVENTS), best_epoch=best[1])
    torch.save(bundle, args.output / (name + ".pt"))
    net.to(DEVICE)
    return dict(best_epoch=best[1], parameters=sum(x.numel() for x in net.parameters()), validation=best[3],
                test=score(net, sets["test"]))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--holdout-metadata", type=Path, required=True)
    cli.add_argument("--mode", choices=("both", "vision", "action"), default="both")
    cli.add_argument("--epochs", type=int, default=36)
    cli.add_argument("--batch-size", type=int, default=192)
    args, remainder = cli.parse_known_args()
    sys.argv = [sys.argv[0], *remainder]
    parser = wan_parser()
    b = parser.parse_args()
    b = resolve_data_keys(merge_yaml_and_args(b.config, parser, b), stage="train")
    torch.manual_seed(5329)
    torch.set_float32_matmul_precision("high")
    test_ids = {json.loads(line)["video"] for line in args.holdout_metadata.read_text().splitlines()}
    sets = {**load_split(b, "train", test_ids), **load_split(b, "test", test_ids)}
    ep = [set(sets[k]["episodes"]) for k in ("train", "val", "test")]
    assert [len(s) for s in ep] == [400, 50, 50] and ep[2] == test_ids
    assert sum(map(len, ep)) == len(set.union(*ep)), "episode leakage"
    out = {}
    for vis in ((False, True) if args.mode == "both" else (args.mode == "vision",)):
        name = "vision_action" if vis else "action_only"
        out[name] = fit(args, sets, vis)
        (args.output / (name + ".validation.json")).write_text(json.dumps(out[name], indent=2) + "\n")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
