"""Simulator event targets shared by reward training and BWM."""
import numpy as np
from ..stage2_reward import OBJECT_SLOTS


def project(points):
    xyz = points - np.array([-.032, -.45, 1.35])
    forward = .6 * xyz[..., 1] - .8 * xyz[..., 2]
    up = .8 * xyz[..., 1] + .6 * xyz[..., 2]
    scale = np.tan(np.deg2rad(37 / 2)) * forward
    return np.stack([xyz[..., 0] / (scale * 4 / 3), -up / scale], -1)


def read_targets(path):
    with np.load(path, allow_pickle=False) as z:
        names = z['event_names'].tolist()
        # Select named columns; the historical release column is never loaded as a target.
        events = z['event'][:, :, [names.index(n) for n in ('lift', 'transport', 'object_stability')]]
        held, aperture = z['gripper_holds'], z['gripper_aperture']
        pos, wrist = z['object_pose'][..., :3], z['wrist_pose']
        support = z['table_support'] | z['fixture_support']
        if 'ground_support' in z:
            support |= z['ground_support']
        slots = [OBJECT_SLOTS.index(s.split('/')[0]) for s in z['target_ids'].tolist()]
    inv = -wrist[:, None, :, 4:7]
    dv = pos[:, :, None] - wrist[:, None, :, :3]
    tw = 2 * np.cross(inv, dv)
    rel = dv + wrist[:, None, :, 3:4] * tw + np.cross(inv, tw)
    attached = held.copy()
    for t in range(len(pos)):
        a = max(0, t - 7)
        window = slice(a, t + 1)
        prior = held[max(0, t-24):a+1].any(0)
        rigid = np.linalg.norm(rel[window] - rel[t], axis=-1).max(0) <= .008
        motion = np.linalg.norm(pos[t] - pos[a], axis=-1) >= .004
        wrist_motion = np.linalg.norm(wrist[t, :, :3] - wrist[a, :, :3], axis=-1) >= .008
        attached[t] |= prior & rigid & motion[:, None] & wrist_motion[None] & ((aperture[window] >= .5).mean(0) >= .75)[None] & ((~support[window]).mean(0) >= .75)[:, None]
    coords = np.zeros((len(pos), 8, 2), np.float32)
    coords[:, slots] = project(pos)
    coords[:, 6:] = project(wrist[..., :3])
    return events, attached, aperture, coords, slots


def grouped_targets(annotation, frame_indices):
    events, held, aperture, _, slots = annotation
    indices = np.asarray(frame_indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or (len(indices)-1) % 4:
        raise ValueError("Expected one anchor frame followed by groups of four")
    groups = [indices[:1], *indices[1:].reshape(-1, 4)]
    target = np.zeros((len(groups), 5*len(OBJECT_SLOTS)+2), dtype=np.float32)
    objects = target[:, :-2].reshape(len(groups), len(OBJECT_SLOTS), 5)
    for t, group in enumerate(groups):
        event = events[group].any(0)
        end = group[-1]
        objects[t, slots] = np.column_stack((event[:, 0], event[:, 1], held[end], event[:, 2]))
        target[t, -2:] = aperture[end] >= 0.5
    return target


def clarity_reference(annotation, frame_indices, reviews):
    """[T,6,4]: group-end GT xy, clarity applicability, offscreen agreement. Reviewed intervals use 0-based inclusive frames."""
    _, _, _, coords, slots = annotation
    idx = np.asarray(frame_indices)
    groups = np.concatenate([np.repeat(idx[:1],4).reshape(1,4), idx[1:].reshape(-1,4)])
    xy = coords[groups, :len(OBJECT_SLOTS)]
    applicable = (np.isfinite(xy) & (np.abs(xy) <= 1)).all(-1)
    offscreen = np.isfinite(xy).all(-1) & (np.abs(xy)>1).any(-1)
    for row in reviews:
        k = OBJECT_SLOTS.index(row["object"])
        affected = (groups >= row["first_frame"]) & (groups <= row["last_frame"])
        offscreen[:, :, k] = np.where(affected, row["label"] == "offscreen", offscreen[:, :, k])
        applicable[:, :, k] = np.where(affected, row["label"] == "clear", applicable[:, :, k])
    result = np.zeros((len(groups),len(OBJECT_SLOTS),4),np.float32)
    result[:,:,:2] = xy[:,-1]
    result[:,slots,2] = applicable.all(1)[:,slots]
    result[:,slots,3] = (offscreen.any(1) & (applicable | offscreen).all(1))[:,slots]
    return result


def release_flow_mask(annotation, frame_indices, history_groups, spatial_shape):
    """Mark the object and its releasing wrists around GT loss-of-hold transitions."""
    _, held, _, xy, slots = annotation
    indices = np.asarray(frame_indices, dtype=np.int64)
    groups = np.concatenate((np.repeat(indices[:1], 4).reshape(1, 4),
                             indices[1:].reshape(-1, 4)))
    height, width = spatial_shape
    mask = np.zeros((len(groups), height, width), dtype=bool)
    was_held = held.any(-1)
    released = was_held[:-1] & ~was_held[1:]
    transitions, objects = np.nonzero(released)
    transitions += 1
    if not len(transitions):
        return mask

    yy, xx = np.meshgrid((np.arange(height) + .5) * 2 / height - 1,
                         (np.arange(width) + .5) * 2 / width - 1, indexing="ij")
    grid = np.stack((xx, yy), axis=-1)
    scale = np.array((width / 2, height / 2))
    for frame, obj in zip(transitions, objects):
        touched_groups = np.flatnonzero((groups == frame).any(1))
        if not len(touched_groups):
            continue
        group = int(touched_groups[0])
        active_wrists = 6 + np.flatnonzero(held[frame - 1, obj])
        bodies = [slots[obj], *active_wrists]
        start, end = max(history_groups, group - 1), min(len(groups), group + 2)
        for t in range(start, end):
            if len(set(groups[t])) < 4:
                continue
            centers = xy[groups[t]][:, bodies].reshape(-1, 2)
            delta = (centers[:, None, None] - grid) * scale
            mask[t] |= (np.square(delta).sum(-1) <= 2.5 ** 2).any(0)
    return mask
