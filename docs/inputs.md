# Driving input format

## Recommended input resolutions

Sizes are height × width in pixels. The five-source entries apply to the Driving 245k checkpoint.

| Dataset and camera | Height × width |
| --- | ---: |
| nuScenes front | 288 × 512 |
| Argoverse 2 ring front center | 416 × 320 |
| Waymo front | 320 × 480 |
| World Engine (nuScenes / Waymo camera family) | 288 × 512 / 320 × 480 |
| nuPlan front (five-source) | 288 × 512 |
| NVIDIA PhysicalAI front wide (five-source) | 288 × 512 |

Resize the full frame and adjust the camera calibration to the resized image before computing rays. Use rectified pinhole calibration for Argoverse 2, Brown lens distortion for Waymo, and native f-theta calibration for NVIDIA PhysicalAI. Express camera poses relative to the first frame. The [five-source training reader](five-data.md#get-the-data) preserves the separate reference resolutions for AV2 and Waymo. The paired evaluation uses front images at the target resolution.

## Inputs

Prepare authorized front-camera RGB clips at 10 Hz with synchronized calibration and poses. The entry point is a JSONL file. Paths are relative to that file. Use one line per clip with a unique filename-safe ID. For example,

```json
{"id":"clip01","base":"clip01","seed":42,"video":"rgb/clip01.mp4","camera":"camera/clip01.npz","latent":"cache/clip01.npy"}
```

- Save camera arrays with `numpy.savez`. Use `c2w` [F,4,4] in meters (right, down, forward), `K` [F,3,3] in resized pixel units and optional `distortion` [F,5] in OpenCV order. Supply `rays` [F,H/32,W/32,3] at patch centers for a custom lens. Each reference image needs an extra grid at the end of this array.
- For 20k, cache unnormalized VAE means [48,T,H/16,W/16] as float32 NPY. Inference uses the first nine RGB frames or three latent frames. The 245k inference path reads RGB directly. Its [training cache](five-data.md#cache-wan-latents) stores standardized latents. The [clip reader](../driving/data/clips.py) defines `PROMPT` for 20k and `FIVE_PROMPT` for 245k.

For a scene stored as a single RGB NPY array, `start` selects the same 49-frame window in the scene video and camera arrays during training. Evaluation rows use `video_start` with a separate, already sliced camera NPZ. Leave both fields out for standalone clips. Add `count` to repeat a training window in the sampler.

[Prepare the datasets](data.md) · [Run inference](inference.md)
