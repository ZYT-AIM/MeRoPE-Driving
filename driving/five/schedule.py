"""Build the three five-source training schedules from the reader's accepted windows."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

# Keep the source proportions fixed even when local coverage differs.
POOLS = dict(nuscenes=18949, av2=13569, waymo=19012, nuplan=300000, physicalai=365071)
# stage: (seed, global batch, updates to consume)
STAGES = {"base": (20260913, 128, 100000), "continue": (20261127, 288, 100000),
          "reference": (20261130, 288, 45000)}


def allocate(budget, sizes):
    quotas, remainders = divmod(budget * sizes, sizes.sum())
    top = np.argsort(-remainders, kind="stable")[:budget - quotas.sum()]
    quotas[top] += 1
    return quotas


def lengths(rng):
    pattern = np.tile([49, 49, 49, 81], (25000, 1))
    return rng.permuted(pattern, axis=1).ravel().astype("u1")


def close_paths(a, b):
    """Whether the discrete Fréchet distance between two trajectories is below 1 m."""
    allowed = cdist(a, b, "sqeuclidean") < 1.
    reachable = np.logical_and.accumulate(allowed[0])
    for row in allowed[1:]:
        entry = reachable | np.r_[False, reachable[:-1]]
        # An entry can advance right until the next disallowed point.
        segment = np.cumsum(~row)
        reachable = row & (np.maximum.accumulate(np.where(entry & row, segment, -1)) == segment)
        if not reachable.any():
            return False
    return reachable[-1]


def prototypes(xy):
    from sklearn.cluster import MiniBatchKMeans

    features = xy.reshape(len(xy), -1)
    km = MiniBatchKMeans(n_clusters=min(256, len(xy)), random_state=20260913, n_init=1, batch_size=65536)
    for i in range(0, len(xy), km.batch_size):
        km.partial_fit(features[i:i+km.batch_size])
    labels = km.predict(features)
    paths = km.cluster_centers_.reshape(-1, 49, 2)
    nearest = np.full(len(paths), -1)
    for i in np.argsort(-np.bincount(labels, minlength=len(paths)), kind="stable"):
        if nearest[i] >= 0:
            continue
        nearest[i] = i
        near = np.linalg.norm(paths[:, -1] - paths[i, -1], axis=1) < 1
        for j in np.flatnonzero(near & (nearest < 0)):
            if close_paths(paths[i], paths[j]):
                nearest[j] = i
    return nearest[labels]


def balance(labels, scenes, count, rng):
    """Give prototypes equal draws and cycle through scenes within each prototype."""
    groups = np.unique(labels)
    quota, extra = divmod(count, len(groups))
    draws = []
    for i, cluster in enumerate(groups):
        members = np.flatnonzero(labels == cluster)
        # Window IDs are stored by scene. Visit every scene before taking second choices.
        buckets = [list(rows) for _, rows in groupby(members, key=scenes.__getitem__)]
        order = rng.permutation(len(buckets))
        for bucket in buckets:
            rng.shuffle(bucket)
        ids = [idx for j in order for idx in buckets[j]]
        levels = [n for j in order for n in range(len(buckets[j]))]
        cycle = np.asarray(ids)[np.argsort(levels, kind="stable")]
        draws.append(np.resize(cycle, quota + (i < extra)))
    return rng.permutation(np.concatenate(draws))


def template(features, owners):
    """A 64-clip batch pool for the four trajectory-balanced sources."""
    rng = np.random.default_rng(20260913)
    quotas = allocate(100000, np.array(list(POOLS.values())[:4]))
    source = rng.permutation(np.repeat(np.arange(4), quotas))
    frames = lengths(np.random.default_rng(20260914))
    rows = np.empty((len(source), 64), dtype="u4")
    for i, (xy, ids) in enumerate(zip(features, owners)):
        labels = prototypes(xy)
        print(list(POOLS)[i], len(xy), "windows,", len(np.unique(labels)), "prototypes", flush=True)
        draws = balance(labels, ids, int(quotas[i]) * 64, rng)
        rows[source == i] = draws.reshape(-1, 64)
    return source, frames, rows


def passes(pool, count, rng, tail):
    """Shuffle whole batches, choosing a random subset if a last batch is partial."""
    needed = (count + pool.shape[1] - 1) // pool.shape[1]
    rounds = (needed + len(pool) - 1) // len(pool)
    order = rng.permuted(np.broadcast_to(np.arange(len(pool)), (rounds, len(pool))), axis=1)
    values = pool[order.ravel()[:needed]]
    if count % pool.shape[1]:
        tail.shuffle(values[-1])
    return values.ravel()[:count]


def build(stage, sizes, batches):
    seed, batch, steps = STAGES[stage]
    rng = np.random.default_rng(seed)
    tail = np.random.default_rng([seed, 1])
    frames = lengths(rng)
    rows = np.empty((len(frames), batch), dtype="u4")
    source, length, grouped = batches
    offsets = np.r_[0, np.cumsum(sizes)]
    original = POOLS["physicalai"]
    last = np.arange(original, dtype="u4")
    if stage == "base":
        rng.shuffle(last)
    for f in (49, 81):
        slots = rng.permutation(np.flatnonzero(frames == f))
        counts = allocate(len(slots), np.array(list(POOLS.values())))
        for i, positions in enumerate(np.split(slots, np.cumsum(counts)[:-1])):
            pool = last[:, None] if i == 4 else grouped[(source == i) & (length == f)]
            count = len(positions) * batch
            draw = passes(pool, count, rng, tail)
            if i == 4 and sizes[i] != original:
                # Keep source ordering independent of how many chunks the reader downloaded.
                local = np.arange(sizes[i], dtype="u4")[:, None]
                draw = passes(local, count, np.random.default_rng([seed, f]), tail)
            rows[positions] = draw.reshape(-1, batch) + offsets[i]
    return frames[:steps], rows[:steps]


def main(root):
    paths, sizes, counts, features, owners = [], [], [], [], []
    for source in POOLS:
        numbers, trajectories = [], []
        for path in sorted((root / source).glob("*/scene.npz")):
            with np.load(path) as scene:
                numbers.append(len(scene["starts"]))
                paths.append(str(path.parent.relative_to(root)))
                if source != "physicalai":
                    trajectories.append(scene["trajectory"])
        if not sum(numbers):
            raise ValueError(f"No prepared data for {source}")
        counts.extend(numbers)
        sizes.append(sum(numbers))
        if trajectories:
            features.append(np.concatenate(trajectories))
            owners.append(np.repeat(np.arange(len(numbers)), numbers))
        print(source, len(numbers), "scenes,", sum(numbers), "windows", flush=True)
    plan = root / "plan"
    plan.mkdir(exist_ok=True)
    np.save(plan / "scenes.npy", np.array(paths))
    np.save(plan / "offsets.npy", np.r_[0, np.cumsum(counts)])
    batches = template(features, owners)
    for stage in STAGES:
        frames, rows = build(stage, sizes, batches)
        np.save(plan / f"{stage}_frames.npy", frames)
        np.save(plan / f"{stage}_rows.npy", rows)
        print(stage, len(rows), "updates,", rows.shape[1], "clips per update", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    main(parser.parse_args().data / "five")
