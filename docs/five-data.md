# Five-source training data

This page covers training the 245k model. For evaluation, use only the [three held-out sources](data.md#held-out-windows). For training 20k, use the [paper mixture](data.md#training-mixture).

## Get the data

Follow [installation](install.md). Obtain the datasets from the publishers and check the terms for your use. Keep the original archive layout unless noted below. No clips, camera tracks, original window lists or latent caches are distributed here. The table gives height × width after resizing.

| Training source | Files to obtain | Target view | Other reference views |
| --- | --- | --- | --- |
| [nuScenes](https://www.nuscenes.org/download) | v1.0-trainval metadata, samples and sweeps for all six cameras | CAM_FRONT 288 × 512 | 288 × 512 |
| [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) | train and val, all seven ring cameras, calibration, ego poses and city map filenames | ring_front_center 416 × 320 | 320 × 416 |
| [Waymo Perception](https://waymo.com/open/download/) | v1.4 training TFRecords with all five cameras | FRONT 320 × 480 | Front-left/right 320 × 480, sides 256 × 576 |
| [nuPlan](https://www.nuscenes.org/nuplan#download) | v1.1 train databases and sensor blobs for all eight cameras | CAM_F0 288 × 512 | 288 × 512 |
| [NVIDIA PhysicalAI AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) | Valid train clips, offline calibration, ego motion, front wide video and all seven camera timestamps | camera_front_wide_120fov 288 × 512 | Same front wide camera |

**nuPlan.** The [standard layout](https://github.com/motional/nuplan-devkit/blob/master/docs/dataset_setup.md) combines train and validation databases in `splits/trainval`. Extract only the training database archives to a separate directory and set `TRAIN_DBS` to the folder directly containing the train `.db` files. Keep `sensor_blobs/<log>/<camera>/*.jpg` under the nuPlan root. Logs with no released sensor directory are skipped.

**PhysicalAI.** Use the [publisher's download tools](https://github.com/NVlabs/physical_ai_av) after accepting the dataset terms. Use current archives and the original train split. The reader takes `split` from `clip_index.parquet` or joins `splits/default.parquet` by `clip_id` when stored separately. Preserve `clip_index.parquet` in the root. For each chunk, keep both `calibration/{camera_intrinsics,sensor_extrinsics}.offline/` Parquet tables and unpack the corresponding archives into their feature directories. Each clip needs the following files.

- `labels/egomotion.offline/<clip>.egomotion.offline.parquet`
- `camera/<camera>/<clip>.<camera>.timestamps.parquet` for the seven [camera names](../driving/five/physicalai.py)
- `camera/camera_front_wide_120fov/<clip>.camera_front_wide_120fov.mp4`

The converter uses the native f-theta model, including inverse windshield correction when supplied. It omits clips missing offline calibrations. For a subset, append `--chunks 0 1` with your downloaded chunk numbers.

## Convert

Use a shared directory outside the checkout. Each CPU worker handles distinct scenes. To check the layout, use `python` in place of the `torchrun` prefix and append `--limit 2` to each command. Increase the limit if all windows fail motion screening. For the full run, remove the limit. Use a fresh output root if changing the data or conversion settings.

```bash
python -m pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
export RAW="$PWD/../datasets"
export DATA="$PWD/../driving-data"
export TRAIN_DBS="$RAW/nuplan-train-dbs"
torchrun --standalone --nproc-per-node 4 -m driving.five.prepare nuscenes --root "$RAW/nuscenes" --data "$DATA"
torchrun --standalone --nproc-per-node 4 -m driving.five.prepare av2 --root "$RAW/av2/sensor" --data "$DATA"
torchrun --standalone --nproc-per-node 4 -m driving.five.prepare waymo --root "$RAW/waymo" --data "$DATA"
torchrun --standalone --nproc-per-node 4 -m driving.five.prepare nuplan --root "$RAW/nuplan-v1.1" \
  --train-dbs "$TRAIN_DBS" --data "$DATA"
torchrun --standalone --nproc-per-node 4 -m driving.five.prepare physicalai --root "$RAW/PhysicalAI" --data "$DATA"
```

Use the [multi-node launcher](training.md#full-training) for larger jobs. Choose the process count based on available CPU memory and storage throughput. Conversion writes uint8 NPY images, synchronized frame indices and calibration under `$DATA/five/<source>/<scene>/`. An existing `scene.npz` marks a completed scene. Size the filesystem from a sample of each dataset. One thousand 288 × 512 RGB frames occupy about 422 MiB before VAE encoding.

## Window selection

All targets are front-facing. The converter matches distinct exposures on a 10 Hz grid for every camera. It rejects implausible speeds, pose jumps and time gaps. The stride between candidate starts is 0.5 s for nuScenes, AV2 and Waymo, 1 s for nuPlan and 4 s for PhysicalAI. PhysicalAI also requires alignment within 20 ms. The first 49 frames of an 81-frame window provide its short target.

The historical training pools contained 18,949 nuScenes, 13,569 AV2, 19,012 Waymo, 300,000 nuPlan and 365,071 PhysicalAI windows. The code builds pools from the files you supply. Data versions, local coverage and filtering can change the counts and sampling order. Keep the same prepared directory throughout all stages.

## Build the training schedule

Run once after all conversion workers finish. Keep the output together with the input scene directories.

```bash
python -m driving.five.schedule --data "$DATA"
```

This writes the scene index, window offsets, frame lengths and per-update row numbers under `$DATA/five/plan/`. Each GPU in an update uses the same source and length. Each block of four updates has three 49-frame batches and one 81-frame batch. The builder preserves the historical source proportions even on a subset, so small subsets cause heavy repetition.

The first four sources use balanced groups of 64 windows. The builder clusters the first 49 frames of ego motion in the starting vehicle frame and merges trajectories within 1 m discrete Fréchet distance. It cycles through scenes within each group. PhysicalAI uses shuffled passes over eligible windows. The schedules contain 100,000 updates at batch 128, then 100,000 and 45,000 updates at batch 288. The last stage uses the first 45,000 updates of its 100,000-update sampling schedule.

## Index reference images

After building the schedule, run the following command on CPU. A single process holds the donor metadata and spatial index for one city at a time. For parallel search, use `torchrun` with enough RAM for one copy per worker.

```bash
python -m driving.five.references --data "$DATA"
```

All cameras in the first four rigs contribute images at least 0.5 s apart. A log without an eligible front clip can still supply reference images. A same-log image must fall outside the entire 81-frame exposure interval across all cameras, even for a 49-frame target. Revisit images come from other sessions in the same city. Waymo uses only the current segment. The search checks a 15 m radius, a 2 m height tolerance, a heading difference up to 90° and overlapping fields of view.

The four anchors are frames 0, 16, 32, 48 for short clips and 0, 27, 53, 80 for long clips. Short clips shortlist up to 32 images per anchor and pool before the full exclusion. Long clips apply the exclusion first. Changing the available logs can change the nearest neighbors even for the same target. PhysicalAI uses a separate same-clip search during conversion with a 1 s guard and at least 0.5 s between reference images.

Keep the generated `references.npy` files with their scene data and the matching donor tables under `plan/`. If the set of scenes changes, regenerate both the schedule and the reference index.

## Cache Wan latents

Set `WAN` and `PYTHONPATH` as in [installation](install.md). Distribute scenes across GPUs on one node or use the [multi-node launcher](training.md#full-training) with the same arguments.

```bash
torchrun --standalone --nproc-per-node 8 -m driving.five.cache --wan "$WAN" --data "$DATA"
```

Each scene gets `targets.npy` for 81-frame front clips and `images_<view>.npy` for independently encoded still images. The cache stores FP32 posterior means standardized with Wan's channel statistics. The first 13 of 21 causal latent frames represent the 49-frame clip. The 20k cache has a different format.

Allow about 2.2 MiB per 288 × 512 target and 108 KiB per still, in addition to RGB files. Reruns skip complete files. Keep the same Wan checkpoint, camera order and preprocessing settings, or start with a fresh data directory. After all cache workers finish, continue to [245k training](five-training.md).
