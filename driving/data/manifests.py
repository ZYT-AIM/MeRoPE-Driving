"""Build training draws or held-out controls from scenes exported by sources.py."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from driving.data.sources import SIZES

# Draws per source, including repeats. The two render sets use different lenses.
DRAWS = dict(nuscenes=59934, av2=426624, waymo=51737, render_nuscenes=366754, render_waymo=374951)
UNIQUE = dict(nuscenes=54252, av2=35729, waymo=43066, render_nuscenes=307174, render_waymo=308444)
BASES = dict(nuscenes=43, av2=43, waymo=42)


def candidates(cam, source, frames):
    gaps = np.diff(cam["time"])
    max_gap = 150001 if source == "waymo" else 200001
    k, d = cam["K"], cam["distortion"]
    changed = (np.abs(np.diff(k, axis=0)) > 1e-6).any((1, 2)) | (np.abs(np.diff(d, axis=0)) > 1e-10).any(1)
    bad = np.r_[0, np.cumsum((gaps > max_gap) | changed)]
    span = frames - 1
    return np.flatnonzero(bad[span:] == bad[:-span])


def windows(folder, source, counts):
    for file in sorted(folder.glob("*/camera.npz")):
        with np.load(file) as cam:
            times = cam["time"]
            ego = cam["ego"]
            yaw = np.unwrap(np.arctan2(ego[:, 1, 0], ego[:, 0, 0]))
            arc = distance(ego)
            for i in candidates(cam, source, 49):
                turning = arc[i+48] - arc[i] >= 3 and abs(np.degrees(yaw[i+48] - yaw[i+8])) > 5
                name = f"{source}_{file.parent.name}_{times[i]}"
                selected = name in counts if counts is not None else (i % 5 == 0 or turning)
                if selected:
                    yield name, file.parent, int(i)


def train(root, renders, selection=None):
    counts = json.loads(selection.read_text()) if selection else None
    rng = random.Random(20260913)
    if counts is not None and any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("Training multiplicities must be positive integers")
    temp = root / "train.jsonl.tmp"
    with temp.open("w") as output:
        for source, draws in DRAWS.items():
            folder = root / "train" / source
            if source in SIZES:
                rows = list(windows(folder, source, counts))
            else:
                if not renders:
                    continue
                videos = sorted([*folder.glob("*.mp4"), *folder.glob("*/*.npy")])
                rows = [(f"{source}_{p.stem}", p, 0) for p in videos]
                if len({name for name, _, _ in rows}) != len(rows):
                    raise ValueError(f"Duplicate render IDs in {folder}")
                if counts is not None:
                    rows = [row for row in rows if row[0] in counts]
                if any(not p.with_suffix(".npz").exists() for _, p, _ in rows):
                    raise ValueError(f"Missing camera NPZ in {folder}")
            if not rows:
                raise ValueError(f"No training windows in {folder}")
            if counts is None:
                rng.shuffle(rows)
                rows = rows[:UNIQUE[source]]
            elif sum(counts[name] for name, _, _ in rows) != draws:
                raise ValueError(f"Incorrect number of selected draws for {source}")
            repeats, extra = divmod(draws, len(rows))
            for index, (name, path, start) in enumerate(rows):
                path = path.relative_to(root)
                video, camera = ((path / "rgb.npy", path / "camera.npz") if source in SIZES
                                 else (path, path.with_suffix(".npz")))
                row = dict(id=name, video=str(video), camera=str(camera), start=start,
                           latent=f"cache/train/{source}/{index // 1000}/{name}.npy",
                           count=counts.pop(name) if counts is not None else repeats + int(index < extra))
                print(json.dumps(row), file=output)
            print(source, len(rows), "windows,", draws, "draws")
    if counts:
        raise ValueError("Selection contains windows absent from the input scenes")
    temp.replace(root / "train.jsonl")


def distance(ego):
    return np.r_[0., np.linalg.norm(np.diff(ego[:, :2, 3], axis=0), axis=1).cumsum()]


def steer(ego, side):
    """Add a signed 10% lateral offset along the recorded ego path after frame 8."""
    arc = distance(ego)
    remaining = arc[-1] - arc[8]
    if remaining < 1e-3:
        raise ValueError("A pose-control clip needs motion after the prefix")
    u = np.maximum(arc - arc[8], 0) / remaining
    amplitude = side * arc[-1] / 10
    heading = ego[:, :2, 0]
    if len(ego) == 49:
        # The original short controls follow the path tangent. Long controls use body yaw.
        velocity = np.gradient(ego[:, :2, 3], axis=0)
        moving = np.linalg.norm(velocity, axis=1) > 1e-6
        heading = np.where(moving[:, None], velocity, heading)
    heading = heading / np.linalg.norm(heading, axis=1, keepdims=True)
    lateral = heading[:, ::-1] * [-1, 1]
    steered = ego.copy()
    steered[:, :2, 3] += lateral * (amplitude * u**3 * (2 - u))[:, None]
    if len(ego) == 49:
        velocity = np.gradient(steered[:, :2, 3], axis=0)
        angle = np.arctan2((velocity * lateral).sum(1), (velocity * heading).sum(1))
    else:
        angle = np.arctan(2 * amplitude * u**2 * (3 - 2*u) / remaining)
    steered[:, :3, :3] = Rotation.from_euler("z", angle).as_matrix() @ ego[:, :3, :3]
    steered[:9] = ego[:9]
    return steered


def select(root, source):
    """Choose distinct scenes deterministically. Prefer a moving window near the midpoint."""
    selected = []
    for file in sorted((root / "test" / source).glob("*/camera.npz")):
        with np.load(file) as cam:
            arc = distance(cam["ego"])
            starts = candidates(cam, source, 49)
            if not len(starts):
                continue
            center = int(starts[len(starts) // 2])
            offsets = {}
            for length in (49, 81, 121):
                valid = [int(i) for i in candidates(cam, source, length) if arc[i+length-1] - arc[i+8] >= 3]
                if valid:
                    offsets[str(length)] = min(valid, key=lambda i: abs(i - center))
            selected.append(dict(source=source, scene=file.parent.name, quality=center, pose=offsets))
    selected.sort(key=lambda item: len(item["pose"]) != 3)
    if len(selected) < 144 or len(selected[BASES[source]-1]["pose"]) != 3:
        raise ValueError(f"Insufficient held-out scenes for {source}")
    for index, item in enumerate(selected[:144]):
        if index >= BASES[source]:
            item.pop("pose")
        else:
            item["quality"] = item["pose"]["49"]
        yield item


def test(root, selection):
    quotas = {"quality49": dict.fromkeys(SIZES, 144), **{f"pose{n}": BASES for n in (49, 81, 121)}}
    if selection:
        plan = json.loads(selection.read_text())
    else:
        items = [item for source in SIZES for item in select(root, source)]
        plan = {"quality49": [[x["source"], x["scene"], x["quality"]] for x in items]}
        for n in ("49", "81", "121"):
            plan["pose" + n] = [[x["source"], x["scene"], x["pose"][n]] for x in items if "pose" in x]
    (root / "controls").mkdir(exist_ok=True)
    for split, quota in quotas.items():
        windows = plan[split]
        if len(windows) != sum(quota.values()) or any(
            len({scene for src, scene, _ in windows if src == source}) != count
            for source, count in quota.items()
        ):
            raise ValueError(f"Expected distinct scenes per source for {split}: {quota}")
        rows = []
        pose = split.startswith("pose")
        length = int(split[4:]) if pose else 49
        for seed, (source, scene, start) in enumerate(windows, 42):
            if Path(scene).name != scene or scene in ("", ".."):
                raise ValueError("Invalid scene name")
            folder = Path("test") / source / scene
            with np.load(root / folder / "camera.npz") as data:
                cam = dict(data)
            if start not in candidates(cam, source, length):
                raise ValueError(f"Invalid {split} window in {scene}")
            sl = slice(start, start + length)
            ego = cam["ego"][sl]
            base = f"{source}_{scene}_{start}"
            variants = [("", 0), ("__left", 1), ("__right", -1)] if pose else [("", 0)]
            # All three controls share observations from the unmodified path.
            observed = ego @ cam["extrinsic"][sl]
            origin = np.linalg.inv(observed[0])
            ref = slice(0, 49, 16)
            seconds = np.arange(49) / 10 if length == 49 else (cam["time"][sl] - cam["time"][start]) / 1e6
            for suffix, sign in variants:
                name = base + suffix
                world = steer(ego, sign) @ cam["extrinsic"][sl] if sign else observed
                path = f"controls/{split}_{name}.npz"
                np.savez(root / path, c2w=(origin @ world).astype("f"),
                         K=cam["K"][sl].astype("f"), distortion=cam["distortion"][sl].astype("f"),
                         reference_c2w=(origin @ observed[ref]).astype("f"), reference_time=seconds[ref].astype("f"),
                         reference_K=cam["K"][sl][ref].astype("f"), reference_distortion=cam["distortion"][sl][ref].astype("f"))
                rows.append(dict(id=name, base=base, seed=seed, camera=path, video=str(folder / "rgb.npy"),
                                 video_start=start, latent=f"cache/{split}/{name}.npy"))
        (root / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(split, len(rows))
    (root / "windows.json").write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Training counts or ordered test windows (JSON)")
    parser.add_argument("--real-only", action="store_true", help="Omit both render sets for a training check")
    args = parser.parse_args()
    if args.real_only and args.split != "train":
        parser.error("--real-only applies to training")
    if args.split == "train":
        train(args.data, not args.real_only, args.selection)
    else:
        test(args.data, args.selection)
