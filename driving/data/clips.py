"""Prepared clips, fixed Driving prompt and per-patch camera calibration."""

import json
import os
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch

PROMPT = "This is the video captured by the front-facing camera in the self-driving scenario."
FIVE_PROMPT = "Synchronized videos captured by cameras on a vehicle driving through the scene."
# Wan negative prompt used by FastVideo
NEGATIVE = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
            "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
            "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
            "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
            "in the background, walking backwards")


def records(manifest):
    with Path(manifest).open() as stream:
        for line in stream:
            row = json.loads(line)
            for key in ("camera", "video", "latent", "references"):
                if key in row:
                    row[key] = Path(manifest).parent / row[key]
            yield row


def workers():
    """Read torchrun's global shard and bind this process to its local GPU."""
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return rank, world


def camera(row):
    with np.load(row["camera"]) as data:
        pose, k = data["c2w"], data["K"]
        distortion = data["distortion"] if "distortion" in data else np.zeros((len(k), 5))
    if pose.shape != (len(k), 4, 4) or k.shape[1:] != (3, 3) or distortion.shape != (len(k), 5):
        raise ValueError("Provide one c2w, K and Brown distortion vector per frame")
    if "start" in row:
        window = slice(row["start"], row["start"] + 49)
        return pose[window], k[window], distortion[window]
    return pose, k, distortion


def patch_rays(k, d, height, width):
    """Invert Brown lens distortion at the center of each 32 × 32 RGB patch."""
    y, x = np.mgrid[16:height:32, 16:width:32]
    uv = np.stack((x, y), -1).astype(np.float32).reshape(-1, 1, 2)
    xy = np.stack([cv2.undistortPointsIter(uv, lens, coeff, None, None,
                   (cv2.TERM_CRITERIA_COUNT, 20, 0)) for lens, coeff in zip(k, d)])
    return np.concatenate((xy, np.ones_like(xy[..., :1])), -1).reshape(len(k), height // 32, width // 32, 3)


def geometry(row, height, width, references=False):
    pose, k, d = camera(row)
    indices = list(range(0, len(pose), 4))
    with np.load(row["camera"]) as data:
        if references:
            pose = np.concatenate((pose, data["reference_c2w"]))
            indices.extend(range(-4, 0))
            k = np.concatenate((k, data["reference_K"]))
            d = np.concatenate((d, data["reference_distortion"]))
        if "rays" in data:
            # Align frame zero with the pose window and keep references at the tail.
            scene_rays = data["rays"][row.get("start", 0):]
            rays = scene_rays[indices]
        else:
            rays = patch_rays(k[indices], d[indices], height, width)
    relative = np.linalg.inv(pose[0].astype(np.float64)) @ pose[indices]
    rays = rays.reshape(len(indices), height // 32, width // 32, 3)
    return (torch.as_tensor(x, dtype=torch.float32, device="cuda")[None] for x in (relative, rays))


def reference_times(cam, seconds):
    """Set the eight temporal phase pairs of the appended reference frames."""
    from merope import _phases

    t = torch.as_tensor(seconds, device=cam.grid.device, dtype=torch.float32) * 2.5
    grid = cam.grid.view(cam.shape[0], -1, cam.grid.size(-1))
    grid[-len(t):, :, :8] = _phases(t, 8, 100.)[:, None]


def stats(wan):
    config = json.loads((wan / "vae/config.json").read_text())
    return tuple(torch.tensor(config["latents_" + name], device="cuda").view(1, 48, 1, 1, 1)
                 for name in ("mean", "std"))


@torch.no_grad()
def text(wan, prompts=(PROMPT, NEGATIVE)):
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(wan / "tokenizer")
    model = UMT5EncoderModel.from_pretrained(wan / "text_encoder", dtype=torch.bfloat16).eval().cuda()
    tokens = tokenizer(list(prompts), max_length=512, padding="max_length",
                       truncation=True, return_tensors="pt").to("cuda")
    return model(**tokens).last_hidden_state * tokens.attention_mask.unsqueeze(-1)


def latents(row, prefix=False):
    values = np.load(row["latent"], mmap_mode="r")
    if prefix:
        values = values[:, :3]
    return torch.from_numpy(values.copy()).cuda()[None]


def vae(wan):
    from diffusers import AutoencoderKLWan

    return AutoencoderKLWan.from_pretrained(wan / "vae", torch_dtype=torch.float32).eval().cuda()


def read_video(path, count, start=0):
    import imageio.v3 as iio

    if Path(path).suffix == ".npy":
        video = np.load(path, mmap_mode="r")[start:start+count].copy()
    else:
        video = np.stack(list(islice(iio.imiter(path, plugin="FFMPEG"), start, start + count)))
    if len(video) != count or any(n % 32 for n in video.shape[1:3]):
        raise ValueError("Expected the requested RGB frames at a resolution divisible by 32")
    return video


@torch.no_grad()
def encode(model, rgb):
    video = torch.from_numpy(rgb).cuda().permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    return model.encode(video).latent_dist.mode()
