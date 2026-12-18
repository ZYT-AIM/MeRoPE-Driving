"""Convert a training split to synchronized 81-frame front targets and reference images."""

import argparse
import os
import pickle
import sqlite3
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from driving.data.sources import SIZES, av2, closest, interpolate, matrix, nuscenes, waymo
from driving.five import physicalai

# Preserve the order used to number candidate images around each vehicle.
CAMERAS = {
    "nuscenes": ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT"),
    "av2": ("ring_front_center", "ring_front_left", "ring_side_left", "ring_rear_left",
            "ring_rear_right", "ring_side_right", "ring_front_right"),
    "waymo": (1, 2, 4, 5, 3),
    "nuplan": ("CAM_F0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_B0", "CAM_R2", "CAM_R1", "CAM_R0"),
    "physicalai": physicalai.CAMERAS,
}
FRONT = {source: views[0] for source, views in CAMERAS.items()}


def size(source, name):
    if source == "av2" and name != FRONT[source]:
        return 320, 416
    if source == "waymo" and name in (4, 5):
        return 256, 576
    return SIZES.get(source, (288, 512))


class Calibration(pickle.Unpickler):
    """Read nuPlan's list-valued SQLite fields without importing the devkit."""

    def find_class(self, module, name):
        if module == "nuplan.database.common.data_types" and name in ("Translation", "Rotation", "CameraIntrinsic"):
            return list
        if name == "scalar" and module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            return np._core.multiarray.scalar
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"Unknown calibration type {module}.{name}")


def nuplan(root, train_dbs, rank, world):
    for db in sorted(train_dbs.glob("*.db"))[rank::world]:
        if not (root / "sensor_blobs" / db.stem).is_dir():
            continue  # Some database logs have no sensor release.
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            city = conn.execute("SELECT location FROM log LIMIT 1").fetchone()[0]
            track = conn.execute("SELECT timestamp,x,y,z,qw,qx,qy,qz FROM ego_pose ORDER BY timestamp").fetchall()
            times, unique = np.unique([r[0] for r in track], return_index=True)
            xyzq = np.array([r[1:] for r in track])[unique]
            views = {}
            for token, name, *cal in conn.execute("SELECT token,channel,rotation,translation,intrinsic,distortion FROM camera"):
                rot, translation, k, d = (Calibration(BytesIO(blob)).load() for blob in cal)
                mount = matrix(rot, translation)
                images = conn.execute("SELECT timestamp,filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp",
                                      (token,)).fetchall()
                stamps = np.array([t for t, _ in images])
                right = np.searchsorted(times, stamps).clip(1, len(times)-1)
                valid = (stamps >= times[0]) & (stamps <= times[-1])
                supported = (times[right] - times[right-1] <= 100_000) | (times[right] == stamps) | (times[right-1] == stamps)
                ids = np.flatnonzero(valid & supported)
                poses = interpolate(times, xyzq[:, :3], xyzq[:, 3:], stamps[ids])
                views[name] = [(stamps[j], root / "sensor_blobs" / images[j][1], pose, mount, k, d)
                               for j, pose in zip(ids, poses)]
        finally:
            conn.close()
        yield db.stem, "_".join(db.stem.split("_")[:2]), city, views


def align(times, targets):
    """Match each exposure once. Minimize total timing error if nearest neighbors collide."""
    idx = closest(times, targets)
    if np.all(np.diff(idx) > 0):
        return idx
    # A prefix-minimum dynamic program over feasible positions for each target.
    width = len(times) - len(targets) + 1
    cost = np.abs(times[:width] - targets[0])
    back = []
    for i, t in enumerate(targets[1:], 1):
        best = np.minimum.accumulate(cost)
        change = np.r_[True, best[:-1] > best[1:]]
        back.append(np.maximum.accumulate(np.arange(width) * change))
        cost = best + abs(times[i:i+width] - t)
    path = [cost.argmin()]
    for row in reversed(back):
        path.append(row[path[-1]])
    return np.arange(len(targets)) + path[::-1]


def stable(poses, seconds, ego=None):
    """Reject implausible motion and isolated exposure or pose errors."""
    dt = np.diff(seconds)
    if dt.min() < .04 or dt.max() > .25:
        return False
    xyz = poses[:, :3, 3]
    v = np.diff(xyz, axis=0) / dt[:, None]
    norm = lambda a: np.linalg.norm(a, axis=-1).max()
    if norm(v) > 55 or abs(v[:, 2]).max() > 5:
        return False
    fraction = dt[:-1] / (dt[:-1] + dt[1:])
    if norm(xyz[1:-1] - xyz[:-2] - fraction[:, None] * (xyz[2:] - xyz[:-2])) > .1:
        return False
    t = seconds
    for gap, limit in ((6, None), (3, 10), (3, 20)):
        xyz = (xyz[gap:] - xyz[:-gap]) / (t[gap:] - t[:-gap])[:, None]
        t = (t[gap:] + t[:-gap]) / 2
        if limit and norm(xyz) > limit:
            return False
    rot = Rotation.from_matrix(poses[:, :3, :3])
    if ((rot[:-1].inv() * rot[1:]).magnitude() / dt).max() > 1.5:
        return False
    delta = (rot[:-2].inv() * rot[2:]).as_rotvec()
    between = rot[:-2] * Rotation.from_rotvec(delta * fraction[:, None])
    if (between.inv() * rot[1:-1]).magnitude().max() > np.deg2rad(.75):
        return False
    if ego is not None:
        yaw = np.unwrap(np.arctan2(ego[:, 1, 0], ego[:, 0, 0]))
        rate = np.diff(yaw) / dt
        if abs(rate).max() > 1.2 or abs(2 * np.diff(rate) / (dt[1:] + dt[:-1])).max() > 3:
            return False
    return True


def windows(source, views):
    """Share starts and the full exclusion interval between both training lengths."""
    if min(len(v["time"]) for v in views.values()) < 81:
        return
    if source == "physicalai":
        starts = range(0, 16_000_000, 4_000_000)
    else:
        begin = max(v["time"][0] for v in views.values())
        end = min(v["time"][-1] for v in views.values())
        starts = range(begin, end - 8_000_000 + 1, 1_000_000 if source == "nuplan" else 500_000)
    for start in starts:
        grid = start + np.arange(81) * 100_000
        first, last = np.inf, -np.inf
        for name, view in views.items():
            idx = align(view["time"], grid)
            actual = view["time"][idx]
            if source == "physicalai" and abs(actual - grid).max() > 20_000:
                break
            ego = None
            pose = view["c2w"][idx]
            if name == FRONT[source]:
                front = idx
                ego = view["ego"][idx]
                if source != "physicalai":
                    pose = ego
            if not stable(pose, (actual - actual[0]) / 1e6, ego):
                break
            first = min(first, actual[0])
            last = max(last, actual[-1])
        else:
            yield start, front, (first, last)


def unpack(rows):
    times, images, ego, mount, k, d = zip(*rows)
    return dict(time=np.asarray(times), images=images, ego=np.asarray(ego), c2w=np.asarray(ego) @ mount,
                K=np.asarray(k, dtype=float), distortion=np.asarray(d))


def jpeg(images, indices, k, h, w):
    for row, i in enumerate(indices):
        with Image.open(images[i]) as image:
            k[row, 0] *= w / image.width
            k[row, 1] *= h / image.height
            yield image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)


def write_view(folder, view, shape, target=None, donors=None):
    times = view["time"]
    if donors is None:
        donors = [0]
        for i, time in enumerate(times):
            if time - times[donors[-1]] >= 500_000:
                donors.append(i)
    used = np.unique(np.r_[target.ravel(), donors]) if target is not None else np.asarray(donors)
    h, w = shape
    meta = dict(time=times[used], c2w=view["c2w"][used], donors=np.searchsorted(used, donors))
    if "video" in view:
        meta.update(K=np.tile(view["K"], (len(used), 1, 1)), rays=view["rays"])
        images = physicalai.images(view["video"], view["ids"][used])
    else:
        meta.update(K=view["K"][used], distortion=view["distortion"][used])
        images = jpeg(view["images"], used, meta["K"], h, w)
    video = np.lib.format.open_memmap(folder.with_suffix(".npy"), mode="w+", shape=(len(used), h, w, 3), dtype="u1")
    for i, image in enumerate(images):
        video[i] = image
    video.flush()
    np.savez(folder.with_suffix(".npz"), **meta)
    if target is not None:
        return np.searchsorted(used, target)


def convert(folder, source, log, location, views):
    if (folder / "scene.npz").exists():
        with np.load(folder / "scene.npz") as meta:
            return len(meta["starts"])
    front = FRONT[source]
    if set(views) != set(CAMERAS[source]):
        raise ValueError(f"Missing cameras in {folder.name}")
    if source != "physicalai":
        views = {key: unpack(rows) for key, rows in views.items()}
    kept = list(windows(source, views))
    if not kept and source == "physicalai":
        return 0
    # A log can supply side or revisit images even if it has no eligible front clip.
    starts = np.asarray([item[0] for item in kept], dtype=np.int64)
    target = np.asarray([item[1] for item in kept], dtype=np.int64).reshape(-1, 81)
    bounds = np.asarray([item[2] for item in kept], dtype=np.int64).reshape(-1, 2)
    donors, extra = None, {}
    if source == "physicalai":
        donors, extra = physicalai.references(views[front], target, bounds)
    else:
        ego = views[front]["ego"][target[:, :49]]
        heading = ego[:, 0, :2, 0]
        heading = heading / np.linalg.norm(heading, axis=1, keepdims=True)
        axes = np.stack((heading, heading[:, ::-1] * [-1, 1]), -1)
        xy = ego[:, :, :2, 3] - ego[:, :1, :2, 3]
        extra["trajectory"] = (xy @ axes).astype("f")
    folder.mkdir(exist_ok=True, parents=True)
    names = (front,) if source == "physicalai" else CAMERAS[source]
    for i, name in enumerate(names):
        indices = write_view(folder / str(i), views[name], size(source, name), target if i == 0 else None, donors)
        if i == 0:
            frames = indices
    temp = folder / "scene.tmp.npz"
    np.savez(temp, starts=starts, frames=frames, bounds=bounds, cameras=names, session=log,
             log=folder.name if source == "nuplan" else log, location=location, **extra)
    temp.replace(folder / "scene.npz")
    return len(kept)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=FRONT)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-dbs", type=Path, help="Directory containing only the official nuPlan train DBs")
    parser.add_argument("--chunks", type=int, nargs="+", help="Restrict PhysicalAI to these downloaded chunks")
    parser.add_argument("--limit", type=int, help="Maximum scenes per CPU worker")
    args = parser.parse_args()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if args.source == "nuplan":
        if not args.train_dbs:
            parser.error("Supply --train-dbs separately to exclude validation logs")
        scenes = nuplan(args.root, args.train_dbs, rank, world)
    elif args.source == "physicalai":
        scenes = physicalai.clips(args.root, rank, world, args.chunks)
    else:
        reader = dict(nuscenes=nuscenes, av2=av2, waymo=waymo)[args.source]
        scenes = reader(args.root, "train", rig=True, rank=rank, world=world)
    total = 0
    for i, (scene, log, city, views) in enumerate(islice(scenes, args.limit), 1):
        total += convert(args.data / "five" / args.source / scene, args.source, log, city, views)
        if i % 100 == 0:
            print(args.source, rank, i, "scenes,", total, "windows", flush=True)
    if total == 0 and world == 1:
        parser.error("No eligible 81-frame windows. Check the input files and scene limit.")
    print(args.source, rank, total, "windows", flush=True)


if __name__ == "__main__":
    main()
