"""Map the public Diffusers Wan2.2 checkpoint to the shared MeRoPE network."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from merope import MeRoPE
from model import WanModel


def camera_attention(dim, layer=MeRoPE):
    branch = layer(dim, 6, grid_channels=(16, 8, 8), max_period=(50., 6., 200.))
    for proj in (branch.q, branch.k, branch.v):
        torch.nn.init.xavier_uniform_(proj.weight)
        torch.nn.init.zeros_(proj.bias)
    return branch


def wan_key(name):
    if name == "scale_shift_table":
        return "head.modulation"
    for source, target in (
        ("condition_embedder.text_embedder.linear_1.", "text_embedding.0."),
        ("condition_embedder.text_embedder.linear_2.", "text_embedding.2."),
        ("condition_embedder.time_embedder.linear_1.", "time_embedding.0."),
        ("condition_embedder.time_embedder.linear_2.", "time_embedding.2."),
        ("condition_embedder.time_proj.", "time_projection.1."),
        ("proj_out.", "head.head."), (".scale_shift_table", ".modulation"),
        (".attn1.", ".self_attn."), (".attn2.", ".cross_attn."),
        (".to_q.", ".q."), (".to_k.", ".k."), (".to_v.", ".v."),
        (".to_out.0.", ".o."), (".norm2.", ".norm3."),
        (".ffn.net.0.proj.", ".ffn.0."), (".ffn.net.2.", ".ffn.2."),
    ):
        name = name.replace(source, target)
    return name


def architecture(backbone=WanModel, layer=MeRoPE):
    with torch.device("meta"):
        return backbone("Wan2.2-TI2V-5B", camera=lambda dim: camera_attention(dim, layer),
                        camera_blocks=range(1, 30, 2))


def network(path, *, initialize=False, net=None):
    if net is None:
        net = architecture()
    if initialize:
        state = {}
        for shard in sorted((Path(path) / "transformer").glob("*.safetensors")):
            for name, value in load_file(shard).items():
                state[wan_key(name)] = value
        for i, block in enumerate(net.blocks):
            if block.cam_self_attn is not None:
                for name, value in camera_attention(block.cam_self_attn.q.in_features).state_dict().items():
                    state[f"blocks.{i}.cam_self_attn.{name}"] = value
    else:
        state = load_file(path)
    net.load_state_dict(state, strict=True, assign=True)
    return net
