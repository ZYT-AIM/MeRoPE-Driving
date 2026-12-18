"""Full-parameter, future-only flow matching on 49-frame clips."""

import argparse
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from driving.data.clips import geometry, latents, records, stats, text
from driving.weights import network


def shard(net, world, *, reshard_after_forward=None):
    shape = (world // 4, 4) if world > 4 else (world,)
    names = ("replicate", "shard") if world > 4 else ("shard",)
    mesh = init_device_mesh("cuda", shape, mesh_dim_names=names)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    for module in [*net.blocks, net]:
        fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward)
    return mesh


def export(net, path):
    state = {}
    for key, value in net.state_dict().items():
        tensor = value.full_tensor()
        if dist.get_rank() == 0:
            state[key] = tensor.bfloat16().cpu().contiguous()
    if dist.get_rank() == 0:
        path.parent.mkdir(exist_ok=True, parents=True)
        save_file(state, path)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20_000)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 or (world > 4 and world % 4) or args.steps < 1:
        raise ValueError("Use 2 or 4 GPUs for a short run, 64 GPUs for the paper recipe")
    if args.steps == 20_000 and world != 64:
        raise ValueError("The 20k recipe requires a global batch of 64")
    rows = list(records(args.manifest))
    order = [i for i, row in enumerate(rows) for _ in range(row.get("count", 1))]
    if len(order) < args.steps * world:
        raise ValueError("The manifest has fewer clips than the requested updates")
    seed = 20260913
    random.Random(seed).shuffle(order)
    torch.manual_seed(seed)
    context = text(args.wan)[:1]
    mean, std = stats(args.wan)
    net = network(args.wan, initialize=True).float().train()
    shard(net, world)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.01, fused=True)
    torch.manual_seed(seed + rank)
    for step in range(args.steps):
        row = rows[order[step * world + rank]]
        z = (latents(row) - mean) / std
        if z.shape[1:3] != (48, 13):
            raise ValueError("Training requires 49 frames")
        height, width = z.shape[-2:]
        cam = net.geometry(*geometry(row, height * 16, width * 16))
        noise = torch.randn_like(z)
        u = torch.randint(1000, (), device="cuda") / 1000
        sigma = 5 * u / (1 + 4 * u)
        x = z.lerp(noise, sigma)
        x[:, :, :3] = z[:, :, :3]
        times = torch.full((1, 13, height * width // 4), 1., device="cuda")
        times[:, :3] = 0
        prompt = context * (torch.rand((), device="cuda") >= 0.1)
        optimizer.zero_grad(set_to_none=True)
        pred = net(x.bfloat16(), times.flatten(1) * sigma * 1000, prompt, cam,
                   checkpoint_blocks=True)
        loss = (pred[:, :, 3:].float() - (noise - z)[:, :, 3:]).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            print(f"step={step+1} loss={loss.item():.6f} grad_norm={norm.item():.6f}", flush=True)

    export(net, args.output)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
