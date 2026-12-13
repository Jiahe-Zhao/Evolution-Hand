"""Unified Dual-Camera GPU EGL Renderer (1 Fixed Head Cam + 1 Rigid Palm-Mounted Wrist Cam).
100% identical camera geometry across ALL Mineral v3 tasks (Sim2Real-aligned).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from fast_render_4task import apply_high_contrast_theme

# Single unified fixed Head Camera shared identically across ALL 4 scenes
UNIFIED_HEAD_CAM = dict(
    lookat=[-0.135, -0.008, 0.075],
    distance=0.36,
    azimuth=135.0,
    elevation=-35.0,
)


class DualCamEGLRenderer:
    """Renders paired (Head Cam, Rigid Wrist Cam) 224x224 RGB views via GPU EGL."""

    def __init__(self, mj_model, scene_name: str, width: int = 224, height: int = 224):
        self.mj_model = mj_model
        apply_high_contrast_theme(self.mj_model, scene_name)
        self.mj_data = mujoco.MjData(mj_model)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(mj_model, height=self.height, width=self.width)

        # Fixed unified Head Camera
        self.head_cam = mujoco.MjvCamera()
        self.head_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.head_cam.lookat[:] = UNIFIED_HEAD_CAM["lookat"]
        self.head_cam.distance = UNIFIED_HEAD_CAM["distance"]
        self.head_cam.azimuth = UNIFIED_HEAD_CAM["azimuth"]
        self.head_cam.elevation = UNIFIED_HEAD_CAM["elevation"]

        # Rigid Wrist Camera mounted on palm body looking along fingers
        self.wrist_cam = mujoco.MjvCamera()
        self.wrist_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        # Locate palm & index-tip bodies once to calibrate rigid palm-frame camera extrinsics
        bnames = [mj_model.body(i).name for i in range(mj_model.nbody)]
        self.palm_bid = next(i for i, n in enumerate(bnames) if n.endswith("palm"))
        self.idx_bid = next(i for i, n in enumerate(bnames) if n.endswith("link_2_3"))
        self.th_bid = next(i for i, n in enumerate(bnames) if n.endswith("link_1_2"))

        # Calibrate rigid local offset in palm frame at default pose
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        p_pos = self.mj_data.xpos[self.palm_bid].copy()
        p_rot = self.mj_data.xmat[self.palm_bid].reshape(3, 3).copy()
        tip_mid = 0.5 * (self.mj_data.xpos[self.idx_bid] + self.mj_data.xpos[self.th_bid])
        # Forward vector in palm local frame (palm -> fingertip midpoint)
        fwd_world = tip_mid - p_pos
        fwd_local = p_rot.T @ fwd_world
        fwd_u = fwd_local / (np.linalg.norm(fwd_local) + 1e-8)
        # Dorsal/lateral normal from palm -> index vs thumb cross product
        v_ix = p_rot.T @ (self.mj_data.xpos[self.idx_bid] - p_pos)
        v_th = p_rot.T @ (self.mj_data.xpos[self.th_bid] - p_pos)
        up_local = np.cross(v_ix, v_th)
        up_u = up_local / (np.linalg.norm(up_local) + 1e-8)
        # Ensure up_u points generally upward in world (+z) for natural dorsal wrist mount
        if (p_rot @ up_u)[2] < 0:
            up_u = -up_u

        # Palmar/Volar Wrist Root mount (手心侧掌根): sits on palm side of wrist root looking forward into fingertip-object cavity!
        # Zero palm occlusion: sees all fingertips AND the target object unobstructed!
        lat_u = np.cross(up_u, fwd_u)
        lat_u = lat_u / (np.linalg.norm(lat_u) + 1e-8)
        self.wrist_eye_local = -0.068 * fwd_u - 0.038 * up_u + 0.004 * lat_u
        self.wrist_look_local = 0.115 * fwd_u - 0.048 * up_u

    def _update_wrist_cam(self):
        p_pos = self.mj_data.xpos[self.palm_bid]
        p_rot = self.mj_data.xmat[self.palm_bid].reshape(3, 3)
        eye = p_pos + p_rot @ self.wrist_eye_local
        look = p_pos + p_rot @ self.wrist_look_local
        ray = look - eye  # MuJoCo MjvCamera azimuth/elevation follow view ray (eye -> lookat)
        dist = float(np.linalg.norm(ray))
        az = float(np.rad2deg(np.arctan2(ray[1], ray[0])))
        el = float(np.rad2deg(np.arcsin(np.clip(ray[2] / max(dist, 1e-6), -0.999, 0.999))))
        self.wrist_cam.lookat[:] = look
        self.wrist_cam.distance = max(dist, 0.05)
        self.wrist_cam.azimuth = az
        self.wrist_cam.elevation = el

    def render_pair_single(self, qpos_np: np.ndarray):
        nq = self.mj_model.nq
        self.mj_data.qpos[:nq] = qpos_np[:nq]
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.head_cam)
        im_head = self.renderer.render().copy()
        self._update_wrist_cam()
        self.renderer.update_scene(self.mj_data, camera=self.wrist_cam)
        im_wrist = self.renderer.render().copy()
        return im_head, im_wrist

    def render_batch_torch(self, q_view_gpu: torch.Tensor, device: torch.device):
        """Returns (head_u8, wrist_u8) each (N, 3, H, W) uint8 on device."""
        q_np = q_view_gpu.detach().cpu().numpy()
        heads, wrists = [], []
        for i in range(q_np.shape[0]):
            h, w = self.render_pair_single(q_np[i])
            heads.append(h)
            wrists.append(w)
        h_t = torch.from_numpy(np.stack(heads, axis=0)).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=True)
        w_t = torch.from_numpy(np.stack(wrists, axis=0)).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=True)
        return h_t, w_t

    def close(self):
        self.renderer.close()


if __name__ == "__main__":
    import sys
    from PIL import Image, ImageDraw
    sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
    sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_multi5")
    from env_gpu_v2 import MineralV3Latch16GPUEnvV2
    from env_multi5_gpu import MineralV3Multi5GPUEnv
    from env_multi5_gpu_v4 import MineralV3Multi5GPUEnv as MineralV3Multi5GPUEnvV4

    scenes = [
        ("latch16",  lambda: MineralV3Latch16GPUEnvV2(num_envs=1, side="left", sim_dt=0.001, substeps=20, max_steps=220, rand_xyz_m=0, rand_rot_rad=0, rand_finger_rad=0, seed=0)),
        ("keys17",   lambda: MineralV3Multi5GPUEnvV4("keys17", num_envs=1, rand_xyz_m=0, rand_rot_rad=0, rand_finger_rad=0, seed=0)),
        ("handle13", lambda: MineralV3Multi5GPUEnv("handle13", num_envs=1, rand_xyz_m=0, rand_rot_rad=0, rand_finger_rad=0, seed=0)),
        ("pebble07", lambda: MineralV3Multi5GPUEnvV4("pebble07", num_envs=1, rand_xyz_m=0, rand_rot_rad=0, rand_finger_rad=0, seed=0)),
    ]
    W, H = 224, 224
    grid = Image.new("RGB", (W * 4 + 12, H * 2 + 56), (24, 24, 28))
    draw = ImageDraw.Draw(grid)
    for col, (name, make_env) in enumerate(scenes):
        env = make_env()
        env.reset_all()
        ren = DualCamEGLRenderer(env.solver.mj_model, name, width=W, height=H)
        im_h, im_w = ren.render_pair_single(env.q_view[0].cpu().numpy())
        grid.paste(Image.fromarray(im_h), (col * (W + 4), 24))
        grid.paste(Image.fromarray(im_w), (col * (W + 4), H + 52))
        draw.text((col * (W + 4) + 6, 5), f"HEAD (Unified) | {name}", fill=(245, 245, 245))
        draw.text((col * (W + 4) + 6, H + 33), f"WRIST (Palmar Root) | {name}", fill=(160, 225, 255))
        ren.close(); del env
    out = f"{_DATA}/mineral_v3_vla_4task/vla_4task_dualcam_preview.png"
    grid.save(out)
    print(f"[SAVED DUAL-CAM PREVIEW] {out}")
