"""Frame and video features for the 40 predicted frames of each quality clip."""

import torch
from torch.nn import functional as F

from driving.data.clips import read_video


def quality_models(inception, i3d):
    from pytorch_i3d import InceptionI3d
    from torchmetrics.image.fid import NoTrainInceptionV3

    fid = NoTrainInceptionV3("inception-v3-compat", ["2048"], str(inception), antialias=True)
    fvd = InceptionI3d(400, in_channels=3)
    fvd.load_state_dict(torch.load(i3d, weights_only=True, map_location="cpu"))
    return fid.eval().cuda(), fvd.eval().cuda()


@torch.inference_mode()
def features(models, row, video):
    fid, fvd = models
    real = torch.from_numpy(read_video(row["video"], 49, row.get("video_start", 0))).permute(0, 3, 1, 2).cuda()
    result = {}
    for label, frames in (("real", real.float()), ("generated", video * 255)):
        future = frames[9:].contiguous()
        result[label + "_fid"] = fid(future.byte()).cpu().numpy()
        resized = F.interpolate(future.cpu(), (224, 224), mode="bilinear", align_corners=False)
        batch = resized.transpose(0, 1).contiguous()[None]
        result[label + "_fvd"] = fvd((2 * batch / 255 - 1).cuda()).cpu().numpy()
    return result


def frechet(x, y):
    x, y = x.double(), y.double()
    a, b = torch.cov(x.T), torch.cov(y.T)
    cross = torch.linalg.eigvals(a @ b).sqrt().real.sum()
    return float((x.mean(0) - y.mean(0)).square().sum() + a.trace() + b.trace() - 2 * cross)
