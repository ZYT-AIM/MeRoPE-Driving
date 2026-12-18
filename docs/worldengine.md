# Render the fourth source for 20k

Skip this page for evaluation, five-source training or a [real-only check](data.md#public-driving-logs). The 20k mixture uses 49 frames at 10 Hz. Each render needs one RGB clip and a matching camera NPZ. Keep all files local.

## Existing clips

Place your own clips under `$DATA/train/render_nuscenes/` (288 × 512) and `$DATA/train/render_waymo/` (320 × 480). Pair files by stem, such as `clip01.mp4` and `clip01.npz`. Follow the [camera format](inputs.md#inputs) at the final resolution. Stems must be unique within each family. Continue with the [training manifest](data.md#training-mixture).

## Render from assets

Obtain [OpenDriveLab's navtrain assets](https://huggingface.co/datasets/OpenDriveLab/WorldEngine/tree/main/data/sim_engine/assets/navtrain/assets) under the publisher's terms. Follow the [data guide](https://github.com/OpenDriveLab/WorldEngine/blob/main/docs/data_organization.md). One archive is enough to check the pipeline. Only load trusted original scene files. The metadata uses Python pickle.

After [installation](install.md), download the [SimEngine source](https://github.com/OpenDriveLab/WorldEngine/tree/main/projects/SimEngine) and install the Gaussian renderer. Use a CUDA toolkit matching PyTorch and a C++ compiler for gsplat.

```bash
export WE="$PWD/../WorldEngine"
git clone https://github.com/OpenDriveLab/WorldEngine.git "$WE"
export PYTHONPATH="$WE/projects/SimEngine:$PYTHONPATH"
python -m pip install pyquaternion ninja gsplat==1.5.3
export ARCHIVES="$WE/data/sim_engine/assets/navtrain/assets"
hf download OpenDriveLab/WorldEngine --repo-type dataset \
  data/sim_engine/assets/navtrain/assets/part001.tar.gz --local-dir "$WE"
tar -xzf "$ARCHIVES/part001.tar.gz" -C "$ARCHIVES"
export ASSETS="$ARCHIVES"
```

Set `ASSETS` to the directory directly containing the extracted scene directories. Check that `$ASSETS/<scene>/background/<scene>.ckpt` and `$ASSETS/<scene>/video_scene_dict.pkl` exist. For a larger run, unpack more parts in the same layout before rendering. Convert the [nuScenes and Waymo training logs](data.md#public-driving-logs) first.

```bash
python -m driving.data.render --assets "$ASSETS" --data "$DATA" --family nuscenes --limit 1
```

This uses the front camera mount and recorded 6-DoF ego poses in reconstruction coordinates. The script tries a start every five source frames and selects the closest exposure within 25 ms of each 10 Hz sample. It renders the static background and skybox at twice the output dimensions, applies the requested lens and downsamples with Lanczos. The default profiles use three nuScenes and four Waymo focal-length quantiles from the reader's training cameras.

## Supply your own trajectory

Set `PATHS` to a directory of `<scene>/<clip>.npz` files. Each scene name must match its asset directory. Store `c2w` as 49 camera-to-reconstruction transforms [49, 4, 4] at 10 Hz, in meters with camera axes right, down and forward. Use the asset's coordinate origin. The camera mount is already part of these transforms. For example, to extract one path and change it locally, set `SCENE` to an extracted scene name.

```bash
export PATHS="$DATA/paths"
python - <<'PY'
import os
from pathlib import Path
import numpy as np
from driving.data.render import paths

asset = Path(os.environ["ASSETS"]) / os.environ["SCENE"]
_, poses = next(paths(asset, None))
dest = Path(os.environ["PATHS"]) / asset.name
dest.mkdir(parents=True, exist_ok=True)
np.savez(dest / "clip01.npz", c2w=poses)
PY
python -m driving.data.render --assets "$ASSETS" --data "$DATA" --family waymo --trajectories "$PATHS"
```

For a full run, use a fresh data directory with converted logs. On one eight-GPU node, run both commands below. Append `--trajectories "$PATHS"` to each command to use only your paths. For multiple nodes use the [training launcher](training.md#full-training) with `-m driving.data.render`. Each worker handles a disjoint set of assets. Keep the scene list, trajectories and calibration inputs fixed when resuming.

```bash
for family in nuscenes waymo; do
  torchrun --standalone --nproc-per-node 8 -m driving.data.render --assets "$ASSETS" \
    --data "$DATA" --family "$family"
done
python -m driving.data.manifests train --data "$DATA"
```

The renderer writes lossless uint8 RGB NPY and matching NPZ files in per-scene subdirectories of the two render folders. Existing pairs are skipped. Check the render quality and storage budget before scaling up. A clip uses about 21 MiB. Local assets, lens choices and filtering determine which clips enter training. The original camera profiles, trajectories and list of accepted clips are separate from the code.
