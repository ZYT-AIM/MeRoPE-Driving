"""Render 49-frame training clips from local WorldEngine navtrain assets."""

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from driving.data.clips import workers
from driving.data.sources import SIZES, closest, matrix


def paths(asset, trajectories):
    """Yield camera-to-reconstruction poses in optical coordinates at 10 Hz."""
    if trajectories:
        for file in sorted((trajectories / asset.name).glob("*.npz")):
            with np.load(file) as clip:
                pose = clip["c2w"]
            if pose.shape != (49, 4, 4) or not np.isfinite(pose).all():
                raise ValueError(f"Invalid camera path in {file}")
            yield file.stem, pose
        return

    # Only open trusted, original WorldEngine scene metadata.
    with (asset / "video_scene_dict.pkl").open("rb") as stream:
        scenes = pickle.load(stream)
    for i, scene in enumerate(scenes.values()):
        frames = scene["frame_infos"]
        times = np.array([frame["timestamp"] for frame in frames])
        for start in range(0, len(frames), 5):
            grid = times[start] + 100_000 * np.arange(49)
            if grid[-1] > times[-1] + 25_000:
                break
            idx = closest(times, grid)
            if np.max(abs(times[idx] - grid)) > 25_000:
                continue
            front = frames[start]["cams"]["CAM_F0"]
            mount = matrix(front["sensor2ego_rotation"].elements, front["sensor2ego_translation"])
            yield f"{i}_{start}", np.stack([frames[j]["ego2global"] for j in idx]) @ mount


def lenses(folder, bins):
    """Pick representative intrinsics from the reader's converted training scenes."""
    cameras = []
    for file in sorted(folder.glob("*/camera.npz")):
        with np.load(file) as cam:
            cameras.append((cam["K"][0], cam["distortion"][0]))
    if not cameras:
        raise ValueError(f"Convert real training cameras first in {folder}")
    cameras.sort(key=lambda pair: pair[0][0, 0])
    return [cameras[int((i + .5) * len(cameras) / bins)] for i in range(bins)]


def projection(size, k, distortion):
    """Cover every output ray with a 2x pinhole raster. Return its K and sampling map."""
    h, w = np.multiply(size, 2)
    lens = np.diag([2., 2., 1.]) @ k
    if not np.any(distortion):
        return lens, None
    y, x = np.mgrid[:h, :w]
    uv = np.stack((x, y), -1).astype(float).reshape(-1, 1, 2)
    xy = cv2.undistortPointsIter(uv, lens, distortion, None, None,
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12))
    xy = xy.reshape(h, w, 2)
    lower, upper = xy.min((0, 1)), xy.max((0, 1))
    scale = np.array([w - 2, h - 2]) / (upper - lower)
    pinhole = np.diag([*scale, 1.])
    pinhole[:2, 2] = .5 - lower * scale
    return pinhole, (xy * scale + pinhole[:2, 2]).astype("f")


def load_scene(asset):
    from worldengine.render.mtgs.gaussian_model.vanilla_gaussian_splatting import VanillaPortableGaussianModel
    from worldengine.render.mtgs.utils.portable_utils import convert_to_attribute_dict

    file = asset / "background" / (asset.name + ".ckpt")
    numpy_types = [np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                   (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(numpy_types):
        state = torch.load(file, map_location="cpu", weights_only=True)
    # The paper used static scenery, with no replay of traffic.
    return [VanillaPortableGaussianModel(convert_to_attribute_dict(state[key]), model_name=key)
            for key in ("background", "skybox") if key in state]


@torch.no_grad()
def render(models, poses, size, lens):
    from gsplat.rendering import rasterization

    h, w = size
    pinhole, remap = lens
    device = models[0].device
    K = torch.as_tensor(pinhole, device=device, dtype=torch.float32)[None]
    parts = [model.get_global_gaussians() for model in models]
    scene = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    frames = []
    for pose in torch.as_tensor(poses, device=device, dtype=torch.float32).split(1):
        colors = torch.cat([m.get_gaussian_rgbs(pose, device=pose.device) for m in models])
        image, _, _ = rasterization(**scene, colors=colors, viewmats=torch.linalg.inv(pose),
                                    Ks=K, width=2*w, height=2*h, far_plane=1e10,
                                    packed=False, rasterize_mode="antialiased")
        rgb = (image[0].clamp(0, 1) * 255).byte().cpu().numpy()
        if remap is not None:
            rgb = cv2.remap(rgb, remap, None, cv2.INTER_LINEAR)
        frames.append(np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS)))
    return np.stack(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Trusted navtrain assets directory")
    parser.add_argument("--trajectories", type=Path, help="Optional <asset>/<clip>.npz camera paths")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--family", choices=["nuscenes", "waymo"], required=True)
    parser.add_argument("--limit", type=int, help="Number of clips per worker, including completed clips")
    args = parser.parse_args()
    rank, world = workers()
    size = SIZES[args.family]
    train = args.data / "train"
    cameras = lenses(train / args.family, 3 if args.family == "nuscenes" else 4)
    grids = [projection(size, *cam) for cam in cameras]
    folders = sorted(p for p in (args.trajectories or args.assets).iterdir() if p.is_dir())
    if not folders:
        parser.error("No asset directories found")
    count = 0
    for i in range(rank, len(folders), world):
        asset = args.assets / folders[i].name
        out = train / ("render_" + args.family) / asset.name
        models = None
        for j, (name, poses) in enumerate(paths(asset, args.trajectories)):
            stem = asset.name + "_" + name
            video, camera = out / (stem + ".npy"), out / (stem + ".npz")
            if not (video.exists() and camera.exists()):
                if models is None:
                    models = [m.cuda() for m in load_scene(asset)]
                index = (i + j) % len(cameras)
                k, d = cameras[index]
                rgb = render(models, poses, size, grids[index])
                out.mkdir(exist_ok=True, parents=True)
                np.savez(camera, c2w=poses, K=np.tile(k, (49, 1, 1)), distortion=np.tile(d, (49, 1)))
                temp = video.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.save(stream, rgb)
                temp.replace(video)
            count += 1
            if count == args.limit:
                print(f"Worker {rank}: {count} clips")
                return
    if not count and world == 1:
        parser.error("No usable 49-frame trajectories")
    print(f"Worker {rank}: {count} clips")


if __name__ == "__main__":
    main()
