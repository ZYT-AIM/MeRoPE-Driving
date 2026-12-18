# Prepare Driving data

Follow [installation](install.md) first. This page covers 20k training and the shared test set for both checkpoints. For 245k training, follow [five-source data preparation](five-data.md). For one video, use the [demo](../README.md#run-the-demo).

## Public driving logs

Obtain the following datasets from their publishers. Keep the original directory names below each root. For evaluation alone, change `for split in train test` to `for split in test` and go straight to [held-out windows](#held-out-windows).

| Source | Training | Held-out evaluation | Required files |
| --- | --- | --- | --- |
| [nuScenes](https://www.nuscenes.org/download) | v1.0-trainval | v1.0-test | Metadata JSON, samples and sweeps for CAM_FRONT |
| [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) | train and val | test | ring_front_center JPEGs, ego poses and calibration Feather files |
| [Waymo Perception](https://waymo.com/open/download/) | training | validation | v1.4 uncompressed segment TFRecords with FRONT images |

The Waymo reader uses only the protobuf definitions from the Linux x86-64 wheel. Install it without its TensorFlow dependencies. Set the three roots below to your local copies. Use a fresh output directory when changing the source data or preprocessing.

```bash
python -m pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
export RAW="$PWD/../datasets"
export DATA="$PWD/../driving-data"
for split in train test; do
  python -m driving.data.sources nuscenes --root "$RAW/nuscenes" --split "$split" --output "$DATA"
  python -m driving.data.sources av2 --root "$RAW/av2/sensor" --split "$split" --output "$DATA"
  python -m driving.data.sources waymo --root "$RAW/waymo" --split "$split" --output "$DATA"
done
```

[The converter](../driving/data/sources.py) samples the nearest exposure at 10 Hz, resizes the full frame with bicubic interpolation and scales both rows of the intrinsic matrix. It preserves Waymo lens distortion. Each scene produces `rgb.npy` (uint8 RGB) and `camera.npz` under `$DATA/<split>/<source>/<scene>/`. See [camera conventions and sizes](inputs.md). Allow about 80 MiB per 20-second scene before caching latents.

For a quick training check, use only `train` and append `--limit 1` to each converter command. Then run `python -m driving.data.manifests train --data "$DATA" --real-only` and follow the [two-step check](training.md#two-step-check). Use a separate directory for a full run.

## Training mixture

The fourth source consists of [WorldEngine renders](worldengine.md). Render the two camera families from official assets and local paths or import existing MP4 and NPZ pairs. Complete both families before building the full 20k manifest.

| Folder under `train/` | Paper windows | Draws |
| --- | ---: | ---: |
| nuscenes | 54,252 | 59,934 |
| av2 | 35,729 | 426,624 |
| waymo | 43,066 | 51,737 |
| render_nuscenes | 307,174 | 366,754 |
| render_waymo | 308,444 | 374,951 |
| Total | 748,665 | 1,280,000 |

```bash
python -m driving.data.manifests train --data "$DATA"
```

The default builder samples every fifth start plus turning windows, caps the number of unique windows at the table values and distributes each source's draws as evenly as possible. Check the printed totals. Fewer inputs mean more repeats. For an exact selection, add `--selection counts.json` with a JSON object mapping each selected window ID to its positive integer multiplicity. Real IDs have the form `<source>_<scene>_<timestamp_us>`. Render IDs use `render_<family>_<file_stem>`. The original per-window counts are separate from this repository.

## Held-out windows

```bash
python -m driving.data.manifests test --data "$DATA"
```

This builds an independent benchmark from sorted public scenes. The builder prefers moving windows near each scene's midpoint. It writes `windows.json` and four manifests. To repeat a selection, add `--selection windows.json` with the path to the saved file. Each key (`quality49`, `pose49`, `pose81`, `pose121`) holds ordered triples `[source, scene, start]`. Starts are zero-based indices after resampling. Each length has its own list. Use the original selection for comparison to the paper. The repository does not include that list.

Each pose split has 43 nuScenes, 43 AV2 and 42 Waymo scenes. Each yields the original path and two lateral offsets reaching 10% of total path length. The first nine frames stay fixed. The 49-frame protocol uses path tangents for steering. The 81- and 121-frame protocols use ego headings. Quality uses 144 original clips per dataset. Seeds start at 42 in each split and advance once per base. Use a fresh [evaluation](evaluation.md) output for each selection.
