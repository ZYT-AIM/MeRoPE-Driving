"""Train the five-source 245k DiT in three stages with shared AdamW state."""

import argparse
import hashlib
import json
import os
import random
from collections import deque
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from driving.data.clips import FIVE_PROMPT, text
from driving.five.clips import Clips
from driving.five.model import ReferenceAttention, ReferenceWan, camera_geometry
from driving.five.schedule import STAGES
from driving.train import export, shard
from driving.weights import architecture, network

START = {"base": 0, "continue": 100_000, "reference": 200_000}


def flow(z, prefix, seed, position):
    """Use the same sigma and noise stream for either temporal crop at a position."""
    digest = hashlib.sha256(f"{seed}:{position}".encode()).digest()
    rng = torch.Generator(device=z.device).manual_seed(int.from_bytes(digest[:8], "little") % 2**63)
    sigma = torch.randn(1, generator=rng, device=z.device).sigmoid()
    shape = (1, 48, 21, *z.shape[-2:])
    noise = torch.randn(shape, generator=rng, device=z.device, dtype=z.dtype)[:, :, :z.size(2)]
    w = sigma.to(z.dtype)
    x = z * (1 - w) + noise * w
    x[:, :, :prefix] = z[:, :, :prefix]
    return x, noise - z, sigma


def loss(net, sample, context, seed, position, checkpoint_blocks):
    latents, poses, rays, seconds, prefix = sample
    device = context.device
    z, *refs = [torch.as_tensor(a, device=device, dtype=torch.bfloat16)[None] for a in latents]
    poses = torch.as_tensor(poses, device=device)[None]
    directions = [torch.as_tensor(r, device=device)[None] for r in rays]
    cam = camera_geometry(net, poses, directions, seconds)
    x, target, sigma = flow(z, prefix, seed, position)
    spatial = z.size(-2) * z.size(-1) // 4
    tokens = sum(a.numel() // (48 * 4) for a in (z, *refs))
    times = torch.zeros(1, tokens, device=device)
    times[:, prefix * spatial:z.size(2) * spatial] = sigma * 1000
    if random.Random(seed ^ position).random() < 0.1:
        context = torch.zeros_like(context)
    pred = net(x, times, context, cam, references=refs, checkpoint_blocks=checkpoint_blocks)
    return (pred[:, :, prefix:].float() - target[:, :, prefix:].float()).square().mean()


def save(net, optimizer, group, output, step, norms):
    folder = output / f"step-{step}"
    tmp = output / f".step-{step}.tmp"
    model, adam = get_state_dict(net, optimizer)
    # The first shard group holds a complete copy of the hybrid-sharded state.
    if dist.get_rank() < dist.get_world_size(group):
        dcp.save({"model": model, "optimizer": adam}, checkpoint_id=tmp, process_group=group)
    if dist.get_rank() == 0:
        (tmp / "step.json").write_text(json.dumps({"step": step, "norms": list(norms)}))
        tmp.rename(folder)
    dist.barrier()


def restore(net, optimizer, group, output, step):
    folder = output / f"step-{step}"
    record = json.loads((folder / "step.json").read_text())
    if record["step"] != step:
        raise ValueError("Checkpoint step differs from the schedule cursor")
    model, adam = get_state_dict(net, optimizer)
    state = {"model": model, "optimizer": adam}
    dcp.load(state, checkpoint_id=folder, process_group=group)
    set_state_dict(net, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    if {int(v["step"].item()) for v in optimizer.state.values()} != {step}:
        raise ValueError("AdamW and schedule steps differ")
    return record["norms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--resume", type=int, help="Resume from this completed global update")
    parser.add_argument("--until", type=int, help="Stop and save after this global update")
    parser.add_argument("--checkpoint-blocks", action="store_true", help="Recompute blocks to reduce memory")
    args = parser.parse_args()
    seed, batch, steps = STAGES[args.stage]
    offset = START[args.stage]
    start = offset if args.resume is None else args.resume
    stop = offset + steps if args.until is None else args.until
    export_only = args.stage == "reference" and start == stop == 245_000
    if not export_only and not offset <= start < stop <= offset + steps:
        parser.error(f"Use {offset} <= resume < until <= {offset + steps}")
    world = int(os.environ["WORLD_SIZE"])
    if world < 4 or world % 4 or batch % world:
        parser.error(f"Use a multiple of four GPUs that divides the global batch of {batch}")
    interval = 5000 if args.stage == "reference" else 20000
    saves = [i for i in range(start + 1, stop + 1) if i == stop or i % interval == 0]
    if any((args.output / f"step-{i}").exists() for i in saves):
        parser.error("A checkpoint already exists. Resume from it or use a new output directory.")
    if start and not (args.output / f"step-{start}/step.json").is_file():
        parser.error(f"Missing checkpoint for global update {start}")

    if not export_only:
        clips = Clips(args.data, args.stage)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device)
    rank, accumulation = dist.get_rank(), batch // world
    if not export_only:
        context = text(args.wan, [FIVE_PROMPT])
    torch.manual_seed(seed)
    net = architecture(ReferenceWan, ReferenceAttention)
    if start:
        net.to_empty(device="cpu")
    else:
        net = network(args.wan, initialize=True, net=net).float()
    mesh = shard(net.train(), world, reshard_after_forward=True)
    group = mesh.get_group("shard")
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.01)
    norms = deque(maxlen=100)
    if start:
        previous = restore(net, optimizer, group, args.output, start)
        if start > offset:
            norms.extend(previous)

    for step in range(start + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        first = (step - offset - 1) * batch
        for position in range(first + rank, first + batch, world):
            value = loss(net, clips[position], context, seed, position, args.checkpoint_blocks) / accumulation
            value.backward()
            total += value.detach()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        dist.all_reduce(total, op=dist.ReduceOp.AVG)
        if not torch.isfinite(total + norm):
            raise FloatingPointError(f"Non-finite loss or gradient at update {step}")
        optimizer.step()
        norms.append(norm.item())
        if rank == 0:
            print(f"step={step} loss={total.item():.6f} grad_norm={norms[-1]:.6f}", flush=True)
        if args.stage == "reference" and len(norms) == 100 and sorted(norms)[50] > 1:
            raise FloatingPointError("Median gradient norm exceeded 1 over the last 100 updates")
        if step in saves:
            save(net, optimizer, group, args.output, step, norms)
    if stop == 245_000:
        export(net, args.output / "MeRoPE-Driving-245k.safetensors")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
