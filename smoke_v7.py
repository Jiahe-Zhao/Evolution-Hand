"""Six V7 GPU environments and both cameras. No model downloads or weights."""
import argparse
import mineral_paths
import run_6task_dualcam_v7_humanlike as v
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Trusted V7 checkpoint for optional closed-loop inference")
    args = parser.parse_args()
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
        assert list(ck["task_names"]) == v.TASK_NAMES
        policy = v.DualCamMultiTaskSmolVLA(obs_dim=312, act_dim=27,
            task_prompts=ck["task_prompts"], chunk_size=8, unfreeze_last_k=0)
        policy.load_state_dict(ck["model"])
        policy.eval()
    for tid, name in enumerate(v.TASK_NAMES):
        if name == "latch16":
            env = v.HumanlikeLatch16Env(num_envs=2, side="left", sim_dt=0.001, substeps=20)
        else:
            cls = v.HumanlikeMultiEnv if name in ("handle13", "fruit02") else v.MineralV3Multi9GPUEnv
            env = cls(name, num_envs=2, seed=999)
        env.reset_all()
        obs, reward, *_ = env.step(torch.zeros(2, env.act_dim, device="cuda"))
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        renderer = v.DualCamEGLRenderer(env.solver.mj_model, name, width=224, height=224)
        try:
            views = renderer.render_batch_torch(env.q_view, "cuda:0")
            assert len(views) == 2 and all(x.shape[0] == 2 and x.max() > x.min() for x in views)
            if args.checkpoint:
                with torch.no_grad():
                    hb = v.HistoryBufferGPU(2, v.OBS_C_DIM, v.HIST_K, v.HIST_STRIDE, device="cuda:0")
                    hb.reset(v.extract_privfree_obs(env))
                    norm = v.norm_obs(hb.get(), ck["obs_mean"], ck["obs_std"])
                    means, _ = policy.forward(*views, norm, torch.full((2,), tid, device="cuda"))
                    scale = torch.as_tensor(ck["chunk_scale"], device="cuda")
                    act = (means[:, 0] * scale / env.act_scale).clamp(-1, 1)
                    obs, reward, *_ = env.step(act)
                    assert torch.isfinite(means).all() and torch.isfinite(obs).all() and torch.isfinite(reward).all()
            print("PASS", name, obs.shape, env.act_dim, flush=True)
        finally:
            renderer.close()
        del env, renderer

if __name__ == "__main__":
    main()
