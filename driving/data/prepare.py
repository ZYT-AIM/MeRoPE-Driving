"""Prepare one 49-frame, 10 Hz clip for the Driving inference examples."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from driving.data.clips import camera, read_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--camera", type=Path, help="Optional pinhole or Brown calibration NPZ")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this clip")
    args = parser.parse_args()
    rgb = read_video(args.video, 49)
    if args.camera:
        pose, k, distortion = camera({"camera": args.camera})
        if len(pose) != len(rgb):
            raise ValueError("Supply calibration for the first 49 frames")
        with np.load(args.camera) as data:
            if "rays" in data:
                raise ValueError("For a custom lens, supply the full manifest directly")
    else:
        # A synthetic 90-degree pinhole camera moving forward at 5 m/s.
        h, w = rgb.shape[1:3]
        k = np.array([[w / 2, 0, w / 2], [0, w / 2, h / 2], [0, 0, 1.]])
        k = np.repeat(k[None], len(rgb), axis=0)
        pose = np.repeat(np.eye(4)[None], len(rgb), axis=0)
        pose[:, 2, 3] = np.arange(len(rgb)) * 0.5
        distortion = np.zeros((len(rgb), 5))

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "refs.npy", rgb[::16])
    np.savez(out / "camera.npz", c2w=pose, K=k, distortion=distortion,
             reference_c2w=pose[::16], reference_K=k[::16], reference_distortion=distortion[::16])
    row = dict(id="demo", base="demo", seed=42, video=os.path.relpath(args.video, out),
               camera="camera.npz", latent="prefix.npy", references="refs.npy")
    (out / "test.jsonl").write_text(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
