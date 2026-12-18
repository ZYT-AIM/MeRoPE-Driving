"""Driving-only support for reference cameras with different patch grids."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from driving.data.clips import reference_times
from merope import MeRoPE, _Geometry, _grid_phases, _key_value, _query
from model import WanModel, _time_embedding, _video_rope


def camera_geometry(net, poses, rays, seconds):
    """Build the joint camera grid. Each view has directions [B,T,H,W,3]."""
    t, h, w = rays[0].shape[1:4]
    spatial = h * w
    # Waymo side cameras have 144 patches, compared with 150 at the front.
    # Pad only the geometry calculation. Wan always sees the original tokens.
    grids = [r.shape[2:4] for r in rays[1:]]
    sizes = [y * x for y, x in grids]
    flat = [F.pad(r.flatten(2, 3), (0, 0, 0, spatial - n)) for r, n in zip(rays[1:], sizes)]
    directions = torch.cat([rays[0].flatten(2, 3), *flat], dim=1).unflatten(2, (h, w))
    cam = net.geometry(poses, directions)
    if not grids:
        return cam
    # AV2 side views have the same area as the front but transpose its raster.
    for i, (y, x) in enumerate(grids, start=t):
        if (y, x) != (h, w):
            start = i * spatial
            cam.grid[start:start + y * x] = _grid_phases((1, y, x), (16, 8, 8), "interleaved", poses.device)
    reference_times(cam, seconds)
    if min(sizes) == spatial:
        return cam
    keep = torch.cat([torch.arange(n, device=poses.device) + i * spatial
                      for i, n in enumerate([spatial] * t + sizes)])
    return cam, keep


class ReferenceAttention(MeRoPE):
    def forward(self, x, geometry):
        if isinstance(geometry, _Geometry):
            return super().forward(x, geometry)
        cam, keep = geometry
        batch, frames, length = cam.anchors.shape[:3]
        heads = (self.num_heads, self.head_dim)
        padded = x.new_zeros(batch, length, x.size(-1)).index_copy(1, keep, x)
        q = _query(self.q(padded).unflatten(-1, heads), cam)
        q = q.reshape(batch * frames, length // frames, *heads)
        # Drop padding before the softmax. No real query can attend to a padded key.
        k = _key_value(self.k(padded).unflatten(-1, heads), cam).index_select(1, keep)
        v = _key_value(self.v(padded).unflatten(-1, heads), cam).index_select(1, keep)
        result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        result = result.transpose(1, 2).reshape(batch, length, *heads)
        values = _query(result, cam, inverse=True).index_select(1, keep)
        return self.o(values.flatten(2))


class ReferenceWan(WanModel):
    """Predict flow for one front clip conditioned on independently encoded images."""

    def forward(self, x, timestep, context, geometry, *, references=(), checkpoint_blocks=False):
        b, c, t, h, w = x.shape
        if all(r.shape[-2:] == (h, w) for r in references):
            video = torch.cat((x, *references), 2) if references else x
            result = super().forward(video, timestep, context, geometry, checkpoint_blocks=checkpoint_blocks,
                                     reference_frames=len(references))
            return result[:, :, :t]

        # Patchify each native raster separately. Every still starts at Wan time zero.
        tokens, phases = [], []
        for view in (x, *references):
            patches = self.patch_embedding(view)
            phases.append(_video_rope(patches.shape[2:], x.device, True))
            tokens.append(patches.flatten(2).transpose(1, 2))
        hidden, rope = torch.cat(tokens, 1), torch.cat(phases)
        context = self.text_embedding(context)
        time = self.time_embedding(_time_embedding(timestep, True).to(hidden.dtype))
        modulation = self.time_projection(time).unflatten(-1, (6, -1)).float()
        for block in self.blocks:
            if checkpoint_blocks and self.training:
                hidden = checkpoint(block, hidden, context, modulation, rope, geometry, use_reentrant=False)
            else:
                hidden = block(hidden, context, modulation, rope, geometry)
        n = tokens[0].size(1)
        prediction = self.head(hidden[:, :n], time[:, :n], True)
        patches = prediction.view(b, t, h // 2, w // 2, 2, 2, c)
        return patches.permute(0, 6, 1, 2, 4, 3, 5).reshape(b, c, t, h, w)
