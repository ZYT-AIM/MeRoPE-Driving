"""Driving evaluation with three seeds for 20k and one paired seed for 245k."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from driving.data.clips import camera, records, workers
from driving.generate import Driving
from driving.quality import features, frechet, quality_models

SPLITS = {"pose49": 384, "pose81": 384, "pose121": 384, "quality49": 432}
OFFSETS = (0, 100000, 200000)


def rotation_error(a, b):
    cosine = (np.sum(a * b, axis=(-2, -1)) - 1) / 2
    return np.degrees(np.arccos(cosine.clip(-1, 1)))


def pose_scores(gt, pred):
    """Score paired [T,4,4] camera-to-world trajectories."""
    gt, pred = gt.astype(np.float64), pred.astype(np.float64)
    if not np.isfinite([gt, pred]).all():
        raise ValueError("Expected finite pose sequences")
    gt = np.linalg.inv(gt[0]) @ gt
    pred = np.linalg.inv(pred[0]) @ pred
    target, estimate = gt[:, :3, 3], pred[:, :3, 3]
    energy = (estimate ** 2).sum()
    scale = max(0, (target * estimate).sum() / energy) if energy > 1e-12 else 0
    delta = np.linalg.norm(target - scale * estimate, axis=1)
    rotation = gt[:, :3, :3] - pred[:, :3, :3]
    normalized = delta / (np.linalg.norm(target, axis=1).max() + 1e-9)
    cammc = np.sqrt((rotation ** 2).sum((1, 2)) + normalized ** 2).sum()
    scores = {"CamMC": float(cammc)}
    if len(gt) == 49:
        scores["rot"] = float(rotation_error(gt[1:, :3, :3], pred[1:, :3, :3]).mean())
        distance = np.linalg.norm(target[-1])
        if distance > 1e-6:
            scores["tr"] = float(100 * delta[1:].mean() / distance)
        i, j = np.triu_indices(len(gt), k=1)
        a, b = [np.linalg.inv(p[i]) @ p[j] for p in (gt, pred)]
        x, y = a[:, :3, 3], b[:, :3, 3]
        u, v = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        cos = np.abs((x * y).sum(1)) / np.maximum(u * v, 1e-30)
        angle = np.degrees(np.arccos(cos.clip(0, 1)))
        angle[(u <= 1e-15) | (v <= 1e-15)] = 180
        joint = np.maximum(angle, rotation_error(a[:, :3, :3], b[:, :3, :3]))
        bins = np.histogram(joint, bins=np.arange(11))[0]
        scores["AUC@10"] = float(100 * bins.cumsum().mean() / len(joint))
    return scores


def pose_model(path):
    from vggt_omega.models import VGGTOmega

    model = VGGTOmega(enable_depth=False)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("dense_head.")})
    return model.eval().cuda()


@torch.inference_mode()
def measure_pose(model, row, video):
    from vggt_omega.utils.load_fn import _balanced_target_shape, _crop_to_supported_aspect_ratio
    from vggt_omega.utils.pose_enc import encoding_to_camera

    gt, intrinsics, lens = camera(row)
    tensors = []
    rgb = (video.permute(0, 2, 3, 1) * 255).byte().cpu().numpy()
    for frame, k, d in zip(rgb, intrinsics, lens, strict=True):
        if np.any(d):
            maps = cv2.initUndistortRectifyMap(k.astype(float), d.astype(float), None,
                                               k.astype(float), frame.shape[1::-1], cv2.CV_32FC1)
            frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        image = _crop_to_supported_aspect_ratio(Image.fromarray(frame))
        h, w = _balanced_target_shape(image.height / image.width, 512, 16)
        tensors.append(to_tensor(image.resize((w, h), Image.Resampling.BICUBIC)))
    prediction = model(torch.stack(tensors).cuda())
    ext, _ = encoding_to_camera(prediction["pose_enc"], (h, w))
    poses = np.tile(np.eye(4), (len(gt), 1, 1))
    poses[:, :3] = ext[0].float().cpu().numpy()
    return pose_scores(gt, np.linalg.inv(poses))


def cases(folder, split):
    rows = list(records(folder / (split + ".jsonl")))
    if len(rows) != SPLITS[split] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Wrong number of unique cases in {split}")
    if split.startswith("pose"):
        groups = {}
        for row in rows:
            groups.setdefault(row["base"], []).append(row["seed"])
        if len(groups) != 128 or any(len(g) != 3 or len(set(g)) != 1 for g in groups.values()):
            raise ValueError("Expected 128 triples with one seed per triple")
    return rows


def run(args):
    pipe = Driving(args.wan, args.weights)
    omega = pose_model(args.omega)
    quality = quality_models(args.inception, args.i3d)
    for mode, offset in protocols(args):
        for split in SPLITS:
            folder = args.output / mode / str(offset) / split
            folder.mkdir(parents=True, exist_ok=True)
            rows = cases(args.data, split)
            for i in range(args.rank, len(rows), args.world):
                row = rows[i]
                if len(camera(row)[0]) != int(split.removeprefix("pose").removeprefix("quality")):
                    raise ValueError("Frame count does not match split")
                video = pipe.enhanced(row, references=mode == "with-ref") if mode else pipe.paper(row, offset)
                identity = dict(id=row["id"], seed=row["seed"] + offset, mode=mode)
                if split.startswith("pose"):
                    result = measure_pose(omega, row, video)
                    (folder / f"{i}.json").write_text(json.dumps({**identity, **result}, allow_nan=False))
                else:
                    np.savez(folder / f"{i}.npz", **identity, **features(quality, row, video))
                print(mode or "20k", offset, split, i, flush=True)


def protocols(args):
    if args.checkpoint == "245k":
        return [("no-ref", 0), ("with-ref", 0)]
    return [("", seed) for seed in (OFFSETS if args.offset is None else [args.offset])]


def aggregate(data, output, mode=""):
    offsets = (0,) if mode else OFFSETS
    results = []
    for seed in offsets:
        metrics = {}
        for split in SPLITS:
            folder = output / mode / str(seed) / split
            real, generated, scores = [], [], []
            for i, row in enumerate(cases(data, split)):
                if split.startswith("pose"):
                    report = json.loads((folder / f"{i}.json").read_text())
                    identity = report
                    scores.append(report)
                else:
                    with np.load(folder / f"{i}.npz") as f:
                        identity = {k: f[k].item() for k in ("id", "seed", "mode") if k in f}
                        real.append((f["real_fid"], f["real_fvd"]))
                        generated.append((f["generated_fid"], f["generated_fvd"]))
                if row["id"] != identity["id"] or identity.get("mode", "") != mode or (
                    (mode or "seed" in identity) and identity["seed"] != row["seed"] + seed
                ):
                    raise ValueError(f"Unexpected case, seed or mode at {split}/{i}")
            if scores:
                for key in ("rot", "tr", "AUC@10", "CamMC") if split == "pose49" else ("CamMC",):
                    label = "CamMC" + split[4:] if key == "CamMC" else key
                    metrics[label] = float(np.mean([r[key] for r in scores if key in r]))
            else:
                for j, key in enumerate(("FID", "FVD")):
                    metrics[key] = frechet(*(torch.from_numpy(np.concatenate([v[j] for v in group]))
                                             for group in (real, generated)))
        metrics["Avg"] = float(np.mean([metrics[f"CamMC{t}"] for t in (49, 81, 121)]))
        results.append(metrics)
    mean = {key: float(np.mean([m[key] for m in results])) for key in results[0]}
    return {"offsets": offsets, "per_seed": results, "mean": mean}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["20k", "245k"], default="20k")
    parser.add_argument("--aggregate", action="store_true")
    for option in ("wan", "weights", "omega", "i3d", "inception"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--offset", type=int, choices=OFFSETS)
    rank, world = workers()
    parser.add_argument("--rank", type=int, default=rank)
    parser.add_argument("--world", type=int, default=world)
    args = parser.parse_args()
    if args.offset is not None and (args.aggregate or args.checkpoint == "245k"):
        parser.error("--offset selects an individual 20k scoring job")
    if args.aggregate:
        if args.checkpoint == "245k":
            report = {mode: aggregate(args.data, args.output, mode) for mode, _ in protocols(args)}
        else:
            report = aggregate(args.data, args.output)
        result = json.dumps(report, allow_nan=False, indent=2)
        (args.output / "metrics.json").write_text(result + "\n")
        print(result)
    elif not 0 <= args.rank < args.world or not all([args.wan, args.weights, args.omega, args.i3d, args.inception]):
        parser.error("Provide a valid shard, Wan, DiT and all three metric weights")
    else:
        run(args)
