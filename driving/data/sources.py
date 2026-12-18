"""Convert public front-camera logs to 10 Hz RGB and calibration, one scene at a time."""

import argparse
from collections import defaultdict
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

SIZES = {"nuscenes": (288, 512), "av2": (416, 320), "waymo": (320, 480)}


def matrix(q, t):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(q, scalar_first=True).as_matrix()
    pose[:3, 3] = t
    return pose


def interpolate(times, xyz, wxyz, queries):
    """Evaluate a vehicle trajectory at image timestamps without extrapolation."""
    times, which = np.unique(times, return_index=True)
    poses = np.tile(np.eye(4), (len(queries), 1, 1))
    rotation = Rotation.from_quat(np.asarray(wxyz)[which], scalar_first=True)
    poses[:, :3, :3] = Slerp(times, rotation)(queries).as_matrix()
    for axis, values in enumerate(np.asarray(xyz)[which].T):
        poses[:, axis, 3] = np.interp(queries, times, values)
    return poses


def nuscenes(root, split, rig=False, rank=0, world=1):
    import ijson

    folder = root / ("v1.0-trainval" if split == "train" else "v1.0-test")

    def table(name):
        with (folder / f"{name}.json").open("rb") as stream:
            yield from ijson.items(stream, "item", use_float=True)

    sensors = {r["token"]: r["channel"] for r in table("sensor")
               if r["channel"] == "CAM_FRONT" or (rig and r["modality"] == "camera")}
    cameras = {r["token"]: r for r in table("calibrated_sensor") if r["sensor_token"] in sensors}
    logs = {r["token"]: r["log_token"] for r in table("scene")}
    owned = set(sorted(logs)[rank::world])
    scenes = {r["token"]: r["scene_token"] for r in table("sample") if r["scene_token"] in owned}
    cities = {r["token"]: r["location"] for r in table("log")}
    groups = defaultdict(list)
    for frame in table("sample_data"):
        key = frame["calibrated_sensor_token"]
        if key in cameras and frame["sample_token"] in scenes:
            groups[scenes[frame["sample_token"]]].append(
                (frame["timestamp"], frame["filename"], frame["ego_pose_token"], key))
    needed = {r[2] for group in groups.values() for r in group}
    poses = {r["token"]: matrix(r["rotation"], r["translation"])
             for r in table("ego_pose") if r["token"] in needed}
    for scene, frames in sorted(groups.items()):
        views = defaultdict(list)
        for time, file, token, key in sorted(frames):
            cal = cameras[key]
            views[sensors[cal["sensor_token"]]].append(
                (time, root / file, poses[token], matrix(cal["rotation"], cal["translation"]),
                 cal["camera_intrinsic"], np.zeros(5)))
        log = logs[scene]
        yield (scene, log, cities[log], views) if rig else (scene, views["CAM_FRONT"])


def closest(times, query):
    right = np.searchsorted(times, query).clip(max=len(times) - 1)
    left = (right - 1).clip(min=0)
    return np.where(times[right] - query < query - times[left], right, left)


def av2(root, split, rig=False, rank=0, world=1):
    from pyarrow.feather import read_table

    def rotation(row):
        return [row[f"q{k}"] for k in "wxyz"]

    def position(row):
        return [row[f"t{k}_m"] for k in "xyz"]

    def calibration(folder, name):
        rows = read_table(folder / "calibration" / f"{name}.feather").to_pylist()
        return {row["sensor_name"]: row for row in rows}

    for part in ("train", "val") if split == "train" else ("test",):
        for log in sorted((root / part).glob("*/city_SE3_egovehicle.feather"))[rank::world]:
            folder = log.parent
            poses = sorted(read_table(log).to_pylist(), key=lambda x: x["timestamp_ns"])
            times = np.array([p["timestamp_ns"] for p in poses])
            extrinsics = calibration(folder, "egovehicle_SE3_sensor")
            lenses = calibration(folder, "intrinsics")
            views = {}
            for name, lens in lenses.items():
                if not (name == "ring_front_center" or (rig and name.startswith("ring_"))):
                    continue
                files = sorted((folder / "sensors/cameras" / name).glob("*.jpg"))
                stamps = np.array([int(path.stem) for path in files], dtype=np.int64)
                if rig:
                    files = [p for p, t in zip(files, stamps) if times[0] // 1000 <= t // 1000 <= times[-1] // 1000]
                    ego = interpolate(times // 1000, list(map(position, poses)), list(map(rotation, poses)),
                                      [int(p.stem) // 1000 for p in files])
                else:
                    indices = closest(times, stamps)
                    if not files or np.any(abs(times[indices] - stamps) > 25_000_000):
                        raise ValueError(f"Missing AV2 images or pose within 25 ms in {folder.name}")
                    ego = [matrix(rotation(poses[i]), position(poses[i])) for i in indices]
                extrinsic = matrix(rotation(extrinsics[name]), position(extrinsics[name]))
                k = [[lens["fx_px"], 0, lens["cx_px"]], [0, lens["fy_px"], lens["cy_px"]], [0, 0, 1]]
                views[name] = [(int(p.stem) // 1000, p, pose, extrinsic, k, np.zeros(5))
                               for p, pose in zip(files, ego)]
            if rig:
                city = next((folder / "map").glob("log_map_archive_*____*_city_*.json"), None)
                if city is None:
                    raise FileNotFoundError(f"Keep the AV2 map filename for revisit matching in {folder / 'map'}")
                location = city.name.split("____")[-1].split("_")[0]
                yield folder.name, folder.name, location, views
            else:
                yield folder.name, views["ring_front_center"]


def waymo(root, split, rig=False, rank=0, world=1):
    from waymo_open_dataset.dataset_pb2 import Frame

    # Optical right/down/forward to vehicle forward/left/up.
    axes = np.eye(4)
    axes[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    folder = root / ("training" if split == "train" else "validation")
    for path in sorted(folder.rglob("*.tfrecord"))[rank::world]:
        views = defaultdict(list)
        with path.open("rb") as stream:
            while header := stream.read(12):
                length = int.from_bytes(header[:8], "little")
                if len(header) != 12 or length > path.stat().st_size - stream.tell() - 4:
                    raise ValueError(f"Invalid uncompressed TFRecord in {path.name}")
                frame = Frame.FromString(stream.read(length))
                stream.read(4)  # trailing CRC
                calibrations = {c.name: c for c in frame.context.camera_calibrations}
                for image in frame.images:
                    if image.name != 1 and not rig:
                        continue
                    lens = calibrations[image.name]
                    fx, fy, x, y, *d = lens.intrinsic
                    k = [[fx, 0, x], [0, fy, y], [0, 0, 1]]
                    views[image.name].append((round(image.pose_timestamp * 1e6), BytesIO(image.image),
                                             np.reshape(image.pose.transform, (4, 4)),
                                             np.reshape(lens.extrinsic.transform, (4, 4)) @ axes, k, d))
        if views:
            scene = frame.context.name
            yield (scene, scene, "", views) if rig else (scene, views[1])


def export(folder, source, rows):
    times, images, ego, extrinsic, k, d = zip(*rows)
    times = np.asarray(times)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"Non-increasing timestamps in {folder.name}")
    indices = np.unique(closest(times, np.arange(times[0], times[-1] + 1, 100_000)))
    h, w = SIZES[source]
    k = np.asarray(k, dtype=float)[indices]
    folder.mkdir(exist_ok=True, parents=True)
    video = np.lib.format.open_memmap(folder / "rgb.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(indices), h, w, 3))
    for i, j in enumerate(indices):
        with Image.open(images[j]) as image:
            k[i, 0] *= w / image.width
            k[i, 1] *= h / image.height
            video[i] = image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    video.flush()
    ego, extrinsic, d = (np.asarray(x)[indices] for x in (ego, extrinsic, d))
    np.savez(folder / "camera.npz", time=times[indices], ego=ego, extrinsic=extrinsic,
             c2w=ego @ extrinsic, K=k, distortion=d)


if __name__ == "__main__":
    readers = {"nuscenes": nuscenes, "av2": av2, "waymo": waymo}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=readers)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--limit", type=int, help="Convert only the first N scenes")
    args = parser.parse_args()
    dest = args.output / args.split / args.source
    count = 0
    for scene, rows in islice(readers[args.source](args.root, args.split), args.limit):
        folder = dest / scene
        if not (folder / "camera.npz").exists():
            export(folder, args.source, rows)
        count += 1
    if not count:
        parser.error("No scenes found. Check the dataset root and split.")
    print(f"{args.source} {args.split}: {count} scenes")
