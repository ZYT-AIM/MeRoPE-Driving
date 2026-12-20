from unittest.mock import patch

import numpy as np
import torch

from driving.data.clips import geometry


def test_scene_rays_follow_poses_and_keep_appended_references(tmp_path):
    camera = tmp_path / "scene.npz"
    frames = np.arange(84)
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    poses[:, 0, 3] = frames ** 2
    rays = np.zeros((len(frames), 1, 1, 3))
    rays[:, 0, 0, 0] = frames
    np.savez(camera, c2w=poses[:80], K=np.tile(np.eye(3), (80, 1, 1)), rays=rays,
             reference_c2w=poses[80:], reference_K=np.tile(np.eye(3), (4, 1, 1)),
             reference_distortion=np.zeros((4, 5)))

    # Run the loader on CPU without changing how it samples the camera arrays.
    def cpu_tensor(x, *, dtype, device):
        return torch.tensor(x, dtype=dtype, device="cpu")

    with patch.object(torch, "as_tensor", cpu_tensor):
        for references in (False, True):
            pose, grid = geometry({"camera": camera, "start": 16}, 32, 32, references)
            expected = np.r_[16:65:4, 80:84] if references else np.arange(16, 65, 4)
            np.testing.assert_array_equal(pose[0, :, 0, 3], expected ** 2 - 16 ** 2)
            np.testing.assert_array_equal(grid[0, :, 0, 0, 0], expected)
