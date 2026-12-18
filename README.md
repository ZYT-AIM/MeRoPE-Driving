# MeRoPE-Driving

[Project](https://qiaozhijian.github.io/merope/) · [Core and citation](https://github.com/ZYT-AIM/MeRoPE#citation) · [Weights](#download-weights) · [Video demos](#video-demos) · [Run the demo](#run-the-demo)

Train, generate and evaluate camera-controlled videos with Wan2.2 and MeRoPE. The **20k** checkpoint corresponds to the paper. The **245k** checkpoint supports generation with or without four reference images. We trained the original models with [FastVideo](https://github.com/hao-ai-lab/FastVideo). This repository uses PyTorch FSDP2 and [Diffusers](https://github.com/huggingface/diffusers).

## Video demos

Each row starts with the same nine observed frames. Open a video below or [compare all three paths side by side](https://qiaozhijian.github.io/merope/#nuscenes).

| Scene | Left offset | Original path | Right offset |
| --- | --- | --- | --- |
| Waymo · Residential neighborhood | [Left](https://qiaozhijian.github.io/media/merope/videos/driving-v2/waymo/left-overlay.mp4) | [Original](https://qiaozhijian.github.io/media/merope/videos/driving-v2/waymo/orig-overlay.mp4) | [Right](https://qiaozhijian.github.io/media/merope/videos/driving-v2/waymo/right-overlay.mp4) |
| Argoverse 2 · Urban intersection | [Left](https://qiaozhijian.github.io/media/merope/videos/driving-v2/av2/left-overlay.mp4) | [Original](https://qiaozhijian.github.io/media/merope/videos/driving-v2/av2/orig-overlay.mp4) | [Right](https://qiaozhijian.github.io/media/merope/videos/driving-v2/av2/right-overlay.mp4) |
| nuScenes · Industrial district | [Left](https://qiaozhijian.github.io/media/merope/videos/driving-v2/nuscenes/left-overlay.mp4) | [Original](https://qiaozhijian.github.io/media/merope/videos/driving-v2/nuscenes/orig-overlay.mp4) | [Right](https://qiaozhijian.github.io/media/merope/videos/driving-v2/nuscenes/right-overlay.mp4) |

[Real-to-Sim](https://qiaozhijian.github.io/media/merope/videos/real2sim/hist-59-compact.mp4) shows two camera paths through a tree-lined corridor using reference images from a previous visit.

## Model

Both checkpoints use the same [MeRoPE](https://github.com/ZYT-AIM/MeRoPE) camera branch.

| Checkpoints | Backbone | Camera blocks (zero-based) | Camera heads × width | Positional encoding channels per head | Latent channels |
| --- | --- | --- | --- | --- | --- |
| Driving 20k and 245k | Wan2.2 TI2V-5B | 1, 3, …, 29 | 6 × 128 | 36 disparity + 36 rotation + 24 translation + 16 time + 8 x + 8 y | 48 |

## Download weights

After [installation](docs/install.md), run these commands in the MeRoPE-Driving directory. Choose `MeRoPE-Driving-20k.safetensors` for the paper or `MeRoPE-Driving-245k.safetensors` for generation with or without reference images. Each file is a full DiT (10.28 GB).

Both [Driving checkpoints on Hugging Face](https://huggingface.co/ZYT-AI/MeRoPE#driving) are for **non-commercial use only**. The [Waymo agreement](https://huggingface.co/ZYT-AI/MeRoPE/blob/main/licenses/Waymo.txt) applies to downstream use and modification.

```bash
MODEL=MeRoPE-Driving-20k.safetensors
hf download ZYT-AI/MeRoPE "$MODEL" licenses/Waymo.txt licenses/Apache-2.0.txt --local-dir .
sha256sum --check --ignore-missing weights.sha256
```

## Reproduction

Run the commands from the repository root. [`driving/data/`](driving/data/) prepares inputs and evaluation windows. [`driving/train.py`](driving/train.py) trains the paper model. [`driving/five/`](driving/five/) contains the five-source data pipeline and trainer. Both checkpoints share [generation](driving/generate.py) and [evaluation](driving/evaluate.py).

Start with [installation and Wan2.2](docs/install.md). With a trained DiT, go directly to [inference](docs/inference.md) or prepare the [shared held-out windows](docs/data.md#held-out-windows) for evaluation. See [resolutions and camera conventions](docs/inputs.md).

| Recipe | Prepare training data | Train and export | Evaluate |
| --- | --- | --- | --- |
| Paper 20k · 49 frames | [Three real datasets](docs/data.md) and [WorldEngine](docs/worldengine.md) | [20k training](docs/training.md) | [Three seeds](docs/evaluation.md#paper-checkpoint) |
| Five-source 245k · 49 and 81 frames | [Five real datasets and multi-camera references](docs/five-data.md) | [Three training stages](docs/five-training.md) | [Paired runs with and without references](docs/evaluation.md#paired-245k-benchmark) |

Obtain the datasets from their publishers. The scripts prepare local windows, camera inputs and VAE caches. We do not distribute datasets, trajectories, caches or the original window selections. Save one test selection and use it for both checkpoints. New selections can produce different scores. Both recipes evaluate 121 frames by extrapolation.

## Run the demo

[Download the 20k checkpoint](#download-weights) or use [your own DiT](docs/training.md). Use a front-facing video you have permission to process, with at least 49 frames at 10 Hz and both dimensions divisible by 32. The example uses the first 49 frames and writes a new directory. Add `--camera clip.npz` to use your own calibration. Otherwise the example simulates a 90° pinhole camera moving forward at 5 m/s.

```bash
python -m driving.data.prepare --video clip.mp4 --output output/input
export DEMO=output/input/test.jsonl
python -m driving.data.cache --wan "$WAN" --manifest "$DEMO" --prefix
python -m driving.generate --wan "$WAN" --manifest "$DEMO" --mode 20k \
  --weights "${DIT:-MeRoPE-Driving-20k.safetensors}" --output output/demo
```

Open `output/demo/demo.mp4` (49 frames at 10 FPS). To compare the two 245k modes, skip the cache step and run the [generation commands](docs/inference.md) with `--manifest "$DEMO"`. The helper extracts four reference frames locally. Only `245k-ref` reads them. The synthetic path is for testing the pipeline.
