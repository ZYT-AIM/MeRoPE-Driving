"""Generate a Driving clip with either released checkpoint."""

import argparse
from itertools import islice
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from diffusers import UniPCMultistepScheduler

from driving.data.clips import (
    FIVE_PROMPT, NEGATIVE, PROMPT, camera, encode, geometry, latents, read_video,
    records, reference_times, stats, text, vae, workers,
)
from driving.weights import network


class Driving:
    def __init__(self, wan, weights):
        self.prompt = text(wan, (PROMPT, NEGATIVE, FIVE_PROMPT))
        self.net = network(weights).to(device="cuda", dtype=torch.bfloat16).eval()
        self.vae = vae(wan)
        self.mean, self.std = stats(wan)

    def decode(self, z):
        pixels = self.vae.decode(z.float() * self.std + self.mean).sample
        if not torch.isfinite(pixels).all():
            raise ValueError("Nonfinite video")
        return (pixels[0].transpose(0, 1) / 2 + 0.5).clamp(0, 1)

    @torch.inference_mode()
    def paper(self, row, offset=0, steps=50):
        frames = len(camera(row)[0])
        if frames not in (49, 81, 121):
            raise ValueError("Expected 49, 81 or 121 frames")
        prefix = (latents(row, prefix=True).bfloat16().float() - self.mean) / self.std
        h, w = prefix.shape[-2:]
        t = (frames + 3) // 4
        cam = self.net.geometry(*geometry(row, h * 16, w * 16))
        rng = torch.Generator().manual_seed(row["seed"] + offset)
        state = torch.randn((1, 48, t, h, w), generator=rng, dtype=torch.bfloat16).cuda()
        schedule = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=5, prediction_type="flow_prediction")
        # FastVideo starts the inference grid at the largest shifted training sigma.
        start = (5 * torch.tensor(.999) / (1 + 4 * torch.tensor(.999))).item()
        schedule.set_timesteps(sigmas=np.linspace(start, 0, steps, endpoint=False), device="cuda")
        mask = torch.ones((1, t, h * w // 4), device="cuda", dtype=state.dtype)
        mask[:, :3] = 0
        state[:, :, :3] = prefix
        for sigma in schedule.timesteps:
            times = mask.flatten(1) * sigma
            pos, neg = (self.net(state.bfloat16(), times, p, cam) for p in self.prompt[:2].chunk(2))
            state = schedule.step(neg + 3 * (pos - neg), sigma, state).prev_sample
            state[:, :, :3] = prefix
        return self.decode(state)

    @torch.inference_mode()
    def enhanced(self, row, references=False, steps=50):
        frames = len(camera(row)[0])
        if frames not in (49, 81, 121):
            raise ValueError("Expected 49, 81 or 121 frames")
        observed = read_video(row["video"], 9, row.get("video_start", 0))
        prefix = encode(self.vae, observed)
        prefix = ((prefix - self.mean) / self.std).bfloat16()
        h, w = prefix.shape[-2:]
        t = (frames + 3) // 4
        cam = self.net.geometry(*geometry(row, h * 16, w * 16, references))
        n = 4 if references else 0
        if references:
            if "references" in row:
                rgb = np.load(row["references"])
            else:
                rgb = read_video(row["video"], 49, row["video_start"])[::16]
            if rgb.shape != (4, h * 16, w * 16, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected four RGB reference images at the target resolution")
            ref = torch.cat([encode(self.vae, frame[None]) for frame in rgb], dim=2)
            ref = ((ref - self.mean) / self.std).bfloat16()
            with np.load(row["camera"]) as data:
                reference_times(cam, data.get("reference_time", [0, 1.6, 3.2, 4.8]))
        rng = torch.Generator(device="cuda").manual_seed(row["seed"])

        def noise(length):
            return torch.randn((1, 48, length, h, w), generator=rng, device="cuda", dtype=prefix.dtype)

        state = noise(21)[:, :, :t].float()
        if t > 21:
            state = torch.cat([state, noise(t - 21).float()], dim=2)
        state[:, :, :3] = prefix
        mask = torch.zeros((1, t + n, h * w // 4), device="cuda")
        mask[:, 3:t] = 1
        schedule = torch.linspace(1, 0, steps + 1, device="cuda")
        for sigma, following in zip(schedule[:-1], schedule[1:]):
            x = state.bfloat16()
            if references:
                x = torch.cat([x, ref], dim=2)
            velocity = self.net(x, mask.flatten(1) * (sigma * 1000), self.prompt[2:], cam,
                                reference_frames=n)
            state += (following - sigma) * velocity[:, :, :t].float()
            state[:, :, :3] = prefix
        # Score at uint8 precision and preserve all nine observed images.
        rgb = (self.decode(state.bfloat16()) * 255).round()
        rgb[:9] = torch.from_numpy(observed).permute(0, 3, 1, 2)
        return rgb / 255


def save_video(video, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    rgb = (video.permute(0, 2, 3, 1) * 255).byte().cpu().numpy()
    imageio.mimsave(path, rgb, fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                    output_params=["-profile:v", "baseline", "-bf", "0", "-movflags", "+faststart"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["20k", "245k", "245k-ref"], required=True)
    args = parser.parse_args()
    rank, world = workers()
    pipe = Driving(args.wan, args.weights)
    for row in islice(records(args.manifest), rank, None, world):
        if args.mode == "20k":
            video = pipe.paper(row)
        else:
            video = pipe.enhanced(row, references=args.mode == "245k-ref")
        save_video(video, args.output / (row["id"] + ".mp4"))


if __name__ == "__main__":
    main()
