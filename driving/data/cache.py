"""Cache raw VAE means for training or the test prefix."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np

from driving.data.clips import encode, read_video, records, vae, workers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prefix", action="store_true")
    args = parser.parse_args()
    rank, world = workers()
    model = vae(args.wan)
    for row in islice(records(args.manifest), rank, None, world):
        path = row["latent"]
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            start = row.get("video_start", row.get("start", 0))
            z = encode(model, read_video(row["video"], 9 if args.prefix else 49, start))
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, z[0].cpu().numpy())
            temp.replace(path)
