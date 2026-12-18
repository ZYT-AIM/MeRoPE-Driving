"""Load scheduled front clips and their reference views."""

import hashlib
from functools import lru_cache

import numpy as np

from driving.data.clips import patch_rays
from driving.five.schedule import STAGES


def condition(pools, position):
    """Return the clean prefix length and at most four reference slots."""
    def key(purpose):
        seed = STAGES["reference"][0]
        message = f"unified-reference-v1:{purpose}:{seed}:{position}".encode()
        return int.from_bytes(hashlib.sha256(message).digest()[:8], "little")

    available = [p[p >= 0] for p in pools if np.any(p >= 0)]
    if not available or key("reference-input-keep") >= int(0.6 * 2**64):
        return 3, ()
    pool = available[key("reference-mode") % len(available)]
    rng = np.random.default_rng(key("reference-selection"))
    chosen = rng.choice(pool, size=min(4, len(pool)), replace=False)
    prefix = 0 if key("condition-prefix-drop") < 2**63 else 3
    return prefix, chosen


@lru_cache(maxsize=32)
def metadata(path):
    with np.load(path) as f:
        return dict(f)


def read_view(folder, view, row, frames=None):
    camera = metadata(folder / f"{view}.npz")
    if frames is None:
        file = f"images_{view}.npy"
        indices = camera["donors"][[row]]
    else:
        file = "targets.npy"
        indices = frames[::4]
    # Wan's causal encoder gives the short clip as the first 13 of 21 latent frames.
    z = np.load(folder / file, mmap_mode="r")[row, :, :len(indices)].copy()
    if "rays" in camera:
        rays = np.repeat(camera["rays"][None], len(indices), axis=0)
    else:
        rays = patch_rays(camera["K"][indices], camera["distortion"][indices],
                          z.shape[-2] * 16, z.shape[-1] * 16)
    return z, camera["c2w"][indices], rays, camera["time"][indices]


class Clips:
    """Index clips by global sample position within a training stage."""

    def __init__(self, data, stage):
        self.root = data / "five"
        plan = self.root / "plan"
        self.scenes = np.load(plan / "scenes.npy")
        self.offsets = np.load(plan / "offsets.npy")
        self.lengths = np.load(plan / f"{stage}_frames.npy")
        self.rows = np.load(plan / f"{stage}_rows.npy", mmap_mode="r")
        self.reference = stage == "reference"
        if self.reference:
            self.donors = {p.stem.removesuffix("_donors"): np.load(p, mmap_mode="r")
                           for p in plan.glob("*_donors.npy")}

    def selection(self, scene, row, length, position):
        if not self.reference:
            return 3, []
        folder = self.root / self.scenes[scene]
        if folder.parent.name == "physicalai":
            pool = metadata(folder / "scene.npz")[f"log{length}"][row]
            prefix, slots = condition([pool], position)
            return prefix, [(scene, 0, slot) for slot in slots]
        pools = np.load(folder / "references.npy", mmap_mode="r")[row, int(length == 81)]
        prefix, ids = condition(pools, position)
        bank = self.donors[folder.parent.name]
        return prefix, [bank[i] for i in ids]

    def __getitem__(self, position):
        length = self.lengths[position // self.rows.shape[1]]
        index = self.rows.flat[position]
        scene = np.searchsorted(self.offsets, index, side="right") - 1
        row = index - self.offsets[scene]
        folder = self.root / self.scenes[scene]
        frames = metadata(folder / "scene.npz")["frames"][row, :length]
        prefix, choices = self.selection(scene, row, length, position)
        views = [read_view(folder, 0, row, frames)]
        views.extend(read_view(self.root / self.scenes[i], v, slot) for i, v, slot in choices)
        latents, poses, rays, times = zip(*views)
        relative = np.linalg.inv(poses[0][0].astype(np.float64)) @ np.concatenate(poses)
        seconds = [(t[0] - times[0][0]) / 1e6 for t in times[1:]]
        return latents, relative.astype("f"), rays, seconds, prefix
