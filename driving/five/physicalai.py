"""Read PhysicalAI AV training clips and unproject native f-theta camera rays."""

import json

import cv2
import numpy as np
import pyarrow.parquet as pq
from numpy.polynomial import polynomial as poly

from driving.data.sources import interpolate, matrix

FRONT = "camera_front_wide_120fov"
CAMERAS = (FRONT, "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov",
           "camera_rear_left_70fov", "camera_rear_right_70fov", "camera_rear_tele_30fov")
SIZE = (288, 512)


def windshield(coefficients, x, y):
    """Evaluate a bivariate polynomial ordered by y degree, then x degree."""
    n = int(np.sqrt(2 * len(coefficients)))
    if n * (n + 1) // 2 != len(coefficients):
        raise ValueError("Invalid windshield polynomial")
    terms = iter(coefficients)
    return sum(next(terms) * x**i * y**j for j in range(n) for i in range(n - j))


def lens(model, pixels=None):
    width, height = model["resolution"]
    cx, cy = model["principal_point"]
    c, d, e = model["linear_cde"]
    h, w = SIZE
    k = np.diag([w / width, h / height, 1.]) @ [[c, d, cx + .5], [e, 1., cy + .5], [0, 0, 1.]]
    if pixels is None:
        y, x = np.mgrid[16:h:32, 16:w:32]
        pixels = np.stack((x, y, np.ones_like(x)), -1)
    xy = (pixels @ np.linalg.inv(k).T)[..., :2]
    radius = np.linalg.norm(xy, axis=-1)
    angle = poly.polyval(radius, model["pixeldist_to_angle_poly"])
    if model["reference_poly"] == "ANGLE_TO_PIXELDIST":
        forward = model["angle_to_pixeldist_poly"]
        for _ in range(3):
            angle -= (poly.polyval(angle, forward) - radius) / poly.polyval(angle, poly.polyder(forward))
    elif model["reference_poly"] != "PIXELDIST_TO_ANGLE":
        raise ValueError("Unknown f-theta polynomial direction")
    if any(model.get("tangential_coeffs") or []) or np.any(angle > model["max_angle"] + 1e-5):
        raise ValueError("Unsupported f-theta lens or uncalibrated patch")
    scale = np.sin(angle) / np.maximum(radius, 1e-12)
    a, b = np.moveaxis(xy * scale[..., None], -1, 0)
    z = np.cos(angle)
    external = model.get("external_distortion_parameters")
    if external:
        if external.get("external_distortion_type", "bivariate-windshield") != "bivariate-windshield":
            raise ValueError("Unsupported external distortion")
        phi, psi = np.arcsin(a.clip(-1, 1)), np.arcsin(b.clip(-1, 1))
        a = np.sin(windshield(external["horizontal_poly_inverse"], phi, psi))
        b = np.sin(windshield(external["vertical_poly_inverse"], phi, psi))
        z = np.sign(z) * np.sqrt(np.maximum(0., 1 - a*a - b*b))
    rays = np.stack((a, b, z), -1)
    if not np.isfinite(rays).all():
        raise ValueError("Non-finite f-theta rays")
    return k, rays


def train_clips(root, chunks=None):
    index = pq.read_table(root / "clip_index.parquet")
    if "split" not in index.column_names:
        labels = pq.read_table(root / "splits/default.parquet", columns=["clip_id", "split"])
        index = index.join(labels, keys="clip_id")
    keep = index.filter(index["clip_is_valid"]).to_pylist()
    return sorted((r["chunk"], r["clip_id"]) for r in keep
                  if r["split"] == "train" and (chunks is None or r["chunk"] in chunks))


def calibration(root, chunk, kind, fields, key):
    name = kind + ".offline"
    path = root / "calibration" / name / f"{name}.chunk_{chunk:04d}.parquet"
    records = pq.read_table(path, columns=["clip_id", key, *fields]).to_pylist()
    return {(r["clip_id"], r[key]): r for r in records}


def clips(root, rank, world, chunks=None):
    previous = None
    for chunk, clip in train_clips(root, chunks)[rank::world]:
        if chunk != previous:
            intrinsics = calibration(root, chunk, "camera_intrinsics", ["model_type", "model_parameters"], "camera_name")
            mounts = calibration(root, chunk, "sensor_extrinsics", ["x", "y", "z", "qw", "qx", "qy", "qz"], "sensor_name")
            previous = chunk
        if any((clip, name) not in mounts or (clip, name) not in intrinsics for name in CAMERAS):
            continue  # The publisher removed some offline calibrations.
        front = intrinsics[clip, FRONT]
        if front["model_type"] != "ftheta":
            raise ValueError("Expected a native f-theta front camera")
        model = json.loads(front["model_parameters"])
        k, rays = lens(model)
        track = pq.read_table(root / "labels/egomotion.offline" / f"{clip}.egomotion.offline.parquet")
        times = track["timestamp"].to_numpy()
        xyz = np.stack([track[v].to_numpy() for v in "xyz"], 1)
        rotations = np.stack([track["q" + v].to_numpy() for v in "wxyz"], 1)
        views = {}
        for name in CAMERAS:
            base = root / "camera" / name / f"{clip}.{name}"
            exposure = pq.read_table(str(base) + ".timestamps.parquet", columns=["timestamp"])["timestamp"].to_numpy()
            if np.any(np.diff(exposure) <= 0):
                raise ValueError(f"Non-monotonic exposure times in {clip}")
            ids = np.flatnonzero((exposure >= times[0]) & (exposure <= times[-1]))
            sample = exposure[ids]
            ego = interpolate(times, xyz, rotations, sample)
            mount = mounts[clip, name]
            extrinsic = matrix([mount["q" + a] for a in "wxyz"], [mount[a] for a in "xyz"])
            views[name] = dict(time=sample, ego=ego, c2w=ego @ extrinsic, ids=ids)
        pixels = np.column_stack((np.linspace(64.5, 447.5, 9), np.full(9, 144.5), np.ones(9)))
        views[FRONT].update(video=str(root / "camera" / FRONT / f"{clip}.{FRONT}.mp4"),
                            K=k, rays=rays.astype("f"), horizon=lens(model, pixels)[1])
        yield clip, clip, "", views


def references(view, windows, bounds):
    """Rank full-rate front frames by distance to the four target camera poses."""
    import shapely

    time, pose = view["time"], view["c2w"]
    positions = pose[:, :3, 3]
    velocity = np.diff(positions, axis=0) / (np.diff(time)[:, None] / 1e6)
    bad = (np.linalg.norm(velocity, axis=1) > 55) | (abs(velocity[:, 2]) > 5)
    arc = view["horizon"] @ pose[:, :2, :3].transpose(0, 2, 1)
    origin = positions[:, None, :2]
    points = origin + 50 * arc / np.linalg.norm(arc, axis=2, keepdims=True)
    cones = shapely.polygons(np.concatenate([origin, points], 1))
    good = shapely.is_valid(cones) & ~(np.r_[bad, False] | np.r_[False, bad])

    def select(pool, anchors):
        result = np.full((len(windows), 4), -1, dtype=int)
        for row, (indices, (start, end)) in enumerate(zip(windows, bounds)):
            eligible = pool & ((time <= start - 1_000_000) | (time >= end + 1_000_000))
            best = np.full(len(time), np.inf)
            for anchor in indices[anchors]:
                delta = positions - positions[anchor]
                distance = np.linalg.norm(delta[:, :2], axis=1)
                aligned = pose[:, :2, 2] @ pose[anchor, :2, 2] >= 0
                nearby = np.flatnonzero(eligible & aligned & (distance <= 15) & (abs(delta[:, 2]) <= 2))
                overlap = shapely.relate_pattern(cones[nearby], cones[anchor], "T********")
                ids = nearby[overlap]
                best[ids] = np.minimum(best[ids], distance[ids])
            for slot in range(4):
                selected = best.argmin()
                if not np.isfinite(best[selected]):
                    break
                result[row, slot] = selected
                best[abs(time - time[selected]) < 500_000] = np.inf
        return result

    short = select(good, [0, 16, 32, 48])
    donors = np.unique(short[short >= 0])
    long = select(np.isin(np.arange(len(time)), donors), [0, 27, 53, 80])
    return donors, {key: np.where(pool < 0, -1, np.searchsorted(donors, pool))
                    for key, pool in (("log49", short), ("log81", long))}


def images(video, indices):
    cap = cv2.VideoCapture(video)
    try:
        cursor = 0
        for index in indices:
            while cursor < index:
                if not cap.grab():
                    raise ValueError("Missing video frame")
                cursor += 1
            ok, bgr = cap.read()
            if not ok:
                raise ValueError("Cannot decode PhysicalAI frame")
            cursor += 1
            yield cv2.resize(bgr, SIZE[::-1], interpolation=cv2.INTER_AREA)[:, :, ::-1]
    finally:
        cap.release()
