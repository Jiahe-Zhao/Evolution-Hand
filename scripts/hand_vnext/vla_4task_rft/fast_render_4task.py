"""High-Contrast Studio GPU EGL Renderer for all 4 Mineral v3 VLA tasks."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

SCENE_CAMERAS = {
    "latch16":  dict(lookat=[-0.155,  0.010, 0.095], distance=0.30, azimuth=135.0, elevation=-28.0),
    "keys17":   dict(lookat=[-0.115, -0.025, 0.098], distance=0.28, azimuth=135.0, elevation=-35.0),
    "handle13": dict(lookat=[-0.170, -0.020, 0.065], distance=0.32, azimuth=135.0, elevation=-30.0),
    "pebble07": dict(lookat=[-0.093,  0.003, 0.055], distance=0.28, azimuth=135.0, elevation=-35.0),
}


def apply_high_contrast_theme(mj_model, scene_name: str):
    """Bright studio lighting + vivid semantic geom colors (visual only, zero physics change)."""
    mj_model.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
    mj_model.vis.headlight.diffuse[:] = [0.85, 0.85, 0.85]
    mj_model.vis.headlight.specular[:] = [0.25, 0.25, 0.25]
    if hasattr(mj_model.vis, "rgba"):
        mj_model.vis.rgba.fog[:] = [0.90, 0.93, 0.96, 1.0]
    for g in range(mj_model.ngeom):
        gname = (mj_model.geom(g).name or "").lower()
        bname = (mj_model.body(mj_model.geom_bodyid[g]).name or "").lower()
        if "floor" in gname or "plane" in gname:
            mj_model.geom_rgba[g] = [0.84, 0.87, 0.90, 1.0]
        elif "rigid_skin" in gname or "link_" in bname or "palm" in bname or "_ax50_" in bname:
            # Distinct warm cream/sand hand color
            mj_model.geom_rgba[g] = [0.88, 0.78, 0.68, 1.0]
        elif "bolt" in bname or "bolt" in gname:
            mj_model.geom_rgba[g] = [0.92, 0.22, 0.18, 1.0]  # bright red bolt
        elif "lid" in bname or "lid" in gname:
            mj_model.geom_rgba[g] = [0.20, 0.50, 0.90, 1.0]  # royal blue lid
        elif "bail" in bname or "arm" in gname or "grip" in gname:
            mj_model.geom_rgba[g] = [0.95, 0.55, 0.12, 1.0]  # vivid orange bail
        elif "neighbor" in bname:
            mj_model.geom_rgba[g] = [0.52, 0.56, 0.62, 1.0]  # muted slate neighbors
        elif scene_name == "pebble07" and "item" in bname:
            mj_model.geom_rgba[g] = [0.16, 0.78, 0.42, 1.0]  # vivid emerald target pebble
        elif scene_name == "handle13" and "item" in bname:
            mj_model.geom_rgba[g] = [0.20, 0.52, 0.72, 1.0]  # teal container
        elif "deck" in gname or "deck" in bname:
            mj_model.geom_rgba[g] = [0.24, 0.29, 0.36, 1.0]  # dark slate keyboard deck
        elif "box" in bname or "body" in gname:
            mj_model.geom_rgba[g] = [0.35, 0.40, 0.48, 1.0]


class MultiTaskEGLRenderer:
    def __init__(self, mj_model, scene_name: str, width: int = 224, height: int = 224):
        self.mj_model = mj_model
        apply_high_contrast_theme(self.mj_model, scene_name)
        self.mj_data = mujoco.MjData(mj_model)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(mj_model, height=self.height, width=self.width)
        cfg = SCENE_CAMERAS[scene_name]
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = cfg["lookat"]
        self.cam.distance = cfg["distance"]
        self.cam.azimuth = cfg["azimuth"]
        self.cam.elevation = cfg["elevation"]

    def render_single(self, qpos_np: np.ndarray) -> np.ndarray:
        nq = self.mj_model.nq
        self.mj_data.qpos[:nq] = qpos_np[:nq]
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.cam)
        return self.renderer.render()

    def render_batch_torch(self, q_view_gpu: torch.Tensor, device: torch.device) -> torch.Tensor:
        q_np = q_view_gpu.detach().cpu().numpy()
        imgs = [self.render_single(q_np[i]) for i in range(q_np.shape[0])]
        arr = np.stack(imgs, axis=0)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=True)

    def close(self):
        self.renderer.close()
