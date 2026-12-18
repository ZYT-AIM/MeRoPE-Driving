"""Index same-log and revisit reference images for the last stage of 245k training."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.spatial import cKDTree

from driving.five.schedule import POOLS

ANCHORS = ((0, 16, 32, 48), (0, 27, 53, 80))
DONOR = np.dtype([("scene", "i4"), ("view", "i4"), ("slot", "i4"), ("time", "i8"),
                  ("xyz", "f8", (3,)), ("yaw", "f8"), ("fov", "f8")])


def half_angle(k, d, width):
    pixels = np.array([[0., k[1, 2]], [width - 1., k[1, 2]]])
    xy = cv2.undistortPoints(pixels, k, d)
    return np.abs(np.arctan(xy[..., 0])).max()


def cone(xy, yaw, half):
    """Project the horizontal field of view onto a 50 m ground-plane sector."""
    angles = yaw[..., None] + half[..., None] * np.linspace(-1, 1, 7)
    arc = np.stack((np.cos(angles), np.sin(angles)), -1)
    origin = xy[..., None, :]
    return shapely.polygons(np.concatenate((origin, origin + 50 * arc), axis=-2))


def catalog(scene_id, folder, nviews):
    for view in range(nviews):
        width = np.load(folder / f"{view}.npy", mmap_mode="r").shape[2]
        with np.load(folder / f"{view}.npz") as cam:
            rows = cam["donors"]
            t, pose = cam["time"][rows], cam["c2w"][rows]
            half = half_angle(cam["K"][0], cam["distortion"][0], width)
        xyz = pose[:, :3, 3]
        dt = np.diff(t) / 1e6
        velocity = np.diff(xyz, axis=0) / np.maximum(dt[:, None], 1e-9)
        bad = (dt <= 0) | (np.linalg.norm(velocity, axis=1) > 55) | (abs(velocity[:, 2]) > 5)
        ok = np.isfinite(pose).all(axis=(1, 2)) & ~(np.r_[bad, False] | np.r_[False, bad])
        ok &= np.linalg.norm(pose[:, :2, 2], axis=1) >= 1e-6
        data = np.empty(ok.sum(), dtype=DONOR)
        data["scene"], data["view"], data["slot"] = scene_id, view, np.flatnonzero(ok)
        data["time"], data["xyz"], data["fov"] = t[ok], xyz[ok], half
        data["yaw"] = np.arctan2(pose[ok, 1, 2], pose[ok, 0, 2])
        yield data


def query(pose, half, bounds, short, scene_id, bank, tree, labels):
    xyz = pose[:3, 3]
    yaw = np.arctan2(pose[1, 2], pose[0, 2])
    if short is None:
        ids = np.asarray(tree.query_ball_point(xyz[:2], r=15.), dtype=int)
    else:
        _, ids = tree.query(xyz[:2], k=512, distance_upper_bound=15.)
        ids = ids[ids < len(bank)]
    donors = bank[ids]
    start, end = bounds
    log, session = labels[scene_id]
    other = labels[donors["scene"]]
    log_pool = (other[:, 0] == log) & ((donors["time"] < start) | (donors["time"] > end))
    revisit = other[:, 1] != session
    aligned = np.cos(donors["yaw"] - yaw) >= 0
    level = abs(donors["xyz"][:, 2] - xyz[2]) <= 2
    # The short list was formed before the full 81-frame exclusion was applied.
    if short is not None:
        front = (donors["view"] == 0) & (donors["time"] >= short[0]) & (donors["time"] <= short[1])
        first = ((other[:, 1] == session) & ~front, revisit)
    else:
        first = (log_pool & level, revisit & level)
    distance = np.linalg.norm(donors["xyz"][:, :2] - xyz[:2], axis=1)
    target = cone(xyz[:2], yaw, half)
    for mask, valid in zip(first, (log_pool, revisit)):
        choices = np.flatnonzero(mask & aligned)
        nearest = choices[np.lexsort((ids[choices], distance[choices]))[:32]]
        nearest = nearest[valid[nearest] & level[nearest]]
        subset = donors[nearest]
        sectors = cone(subset["xyz"][:, :2], subset["yaw"], subset["fov"])
        yield ids[nearest][shapely.is_valid(sectors) & shapely.relate_pattern(sectors, target, "T********")]


def index_scene(folder, scene_id, bank, tree, labels, offset):
    with np.load(folder / "scene.npz") as meta:
        frames, bounds = meta["frames"], meta["bounds"]
    with np.load(folder / "0.npz") as cam:
        pose, time = cam["c2w"], cam["time"]
        width = np.load(folder / "0.npy", mmap_mode="r").shape[2]
        half = half_angle(cam["K"][0], cam["distortion"][0], width)
    # Four anchors, at most 32 neighbors per anchor in each candidate pool.
    pools = np.full((len(frames), 2, 2, 128), -1, dtype="i4")
    for i, (indices, interval) in enumerate(zip(frames, bounds)):
        for length, anchors in enumerate(ANCHORS):
            short = time[indices[[0, 48]]] if length == 0 else None
            found = [query(pose[indices[a]], half, interval, short, scene_id, bank, tree, labels) for a in anchors]
            for mode, matches in enumerate(zip(*found)):
                unique = np.unique(np.concatenate(matches))
                pools[i, length, mode, :len(unique)] = unique + offset
    tmp = folder / "references.tmp.npy"
    np.save(tmp, pools)
    tmp.replace(folder / "references.npy")
    return (pools[..., 0] >= 0).sum(axis=0)


def build(root, source, rank, world):
    plan = root / "plan"
    scenes = np.load(plan / "scenes.npy", mmap_mode="r")
    ids = [i for i, name in enumerate(scenes) if name.startswith(source + "/")]
    labels = np.empty((len(scenes), 2), dtype=int)
    keys, groups, views = {}, {}, {}
    for i in ids:
        folder = root / scenes[i]
        with np.load(folder / "scene.npz") as meta:
            for j, key in enumerate(("log", "session")):
                value = str(meta[key])
                labels[i, j] = keys.setdefault(value, len(keys))
            # With no common map frame (Waymo), search only within this log.
            groups.setdefault(str(meta["location"]) or i, []).append(i)
            views[i] = len(meta["cameras"])
    hits = np.zeros((2, 2), dtype=int)
    lookup, offset = [], 0
    for group in groups.values():
        bank = np.concatenate([part for i in group for part in catalog(i, root / scenes[i], views[i])])
        if rank == 0:
            lookup.append(np.column_stack([bank[k] for k in ("scene", "view", "slot")]))
        jobs = [i for i in group if i % world == rank]
        if jobs:
            tree = cKDTree(bank["xyz"][:, :2])
            for i in jobs:
                hits += index_scene(root / scenes[i], i, bank, tree, labels, offset)
        offset += len(bank)
    if rank == 0:
        np.save(plan / f"{source}_donors.npy", np.concatenate(lookup))
    print(source, rank, "nonempty [log, revisit] at 49 and 81 frames", hits.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    for source in POOLS:
        if source != "physicalai":  # PhysicalAI uses a separate same-clip search during conversion.
            build(args.data / "five", source, rank, world)
