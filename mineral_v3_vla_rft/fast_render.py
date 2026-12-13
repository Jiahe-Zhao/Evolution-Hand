"""Fast GPU EGL batch renderer for Mineral v3 + Scene 16 using MuJoCo Renderer."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch


class FastLatchEGLRenderer:
    """Renders 224x224 RGB frames of Mineral v3 hand + Latch 16 on GPU via EGL."""

    def __init__(self, mj_model, width: int = 224, height: int = 224):
        self.mj_model = mj_model
        self.mj_data = mujoco.MjData(mj_model)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(mj_model, height=self.height, width=self.width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [-0.155, 0.010, 0.095]
        self.cam.distance = 0.30
        self.cam.azimuth = 135.0
        self.cam.elevation = -28.0

    def render_single(self, qpos_np: np.ndarray) -> np.ndarray:
        nq = self.mj_model.nq
        self.mj_data.qpos[:nq] = qpos_np[:nq]
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.cam)
        return self.renderer.render()  # (H, W, 3) uint8

    def render_batch_torch(self, q_view_gpu: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Render all N worlds -> (N, 3, H, W) uint8 tensor on GPU."""
        q_np = q_view_gpu.detach().cpu().numpy()
        imgs = [self.render_single(q_np[i]) for i in range(q_np.shape[0])]
        arr = np.stack(imgs, axis=0)  # (N, H, W, 3)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=True)

    def close(self):
        self.renderer.close()
