"""Cache standardized Wan latents for front clips and individual reference images."""

import argparse
from pathlib import Path

import numpy as np

from driving.data.clips import encode, stats, vae, workers


def cache(path, images, rows, encoder):
    """Write a scene at a time. Each row is a video or one independent image."""
    h, w = images.shape[1:3]
    shape = (len(rows), 48, 1 + (rows.shape[1] - 1) // 4, h // 16, w // 16)
    if path.exists():
        if np.load(path, mmap_mode="r").shape != shape:
            raise ValueError(f"Stale latent cache at {path}")
        return
    tmp = path.with_suffix(".tmp.npy")
    z = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
    for i, indices in enumerate(rows):
        value = encoder(images[indices])
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Invalid VAE output at {path}, row {i}")
        z[i] = value
    z.flush()
    del z
    tmp.replace(path)


def cache_scene(folder, encoder):
    with np.load(folder / "scene.npz") as meta:
        frames, views = meta["frames"], len(meta["cameras"])
    for view in range(views):
        images = np.load(folder / f"{view}.npy", mmap_mode="r")
        if view == 0 and len(frames):
            cache(folder / "targets.npy", images, frames, encoder)
        with np.load(folder / f"{view}.npz") as camera:
            cache(folder / f"images_{view}.npy", images, camera["donors"][:, None], encoder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    rank, world = workers()
    root = args.data / "five"
    model = vae(args.wan)
    mean, std = stats(args.wan)

    def normalized(rgb):
        return ((encode(model, rgb) - mean) / std)[0].cpu().numpy()

    for i, name in enumerate(np.load(root / "plan/scenes.npy")[rank::world], 1):
        cache_scene(root / name, normalized)
        if i % 100 == 0:
            print(rank, i, "scenes cached", flush=True)


if __name__ == "__main__":
    main()
