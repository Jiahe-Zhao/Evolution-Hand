import os
"""Language-Conditioned Multi-Task SmolVLM2-500M Action-Chunk VLA Policy."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = os.getenv("EVOLUTION_VLM", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")


class MultiTaskSmolVLAPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        task_prompts: list,
        chunk_size: int = 8,
        unfreeze_last_k: int = 2,
        init_std: float = 0.008,
        img_size: int = 256,
        device: str = "cuda:0",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.out_dim = chunk_size * act_dim
        self.img_size = img_size
        self.device_str = device

        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.vlm = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device)
        self.vlm_dim = int(self.vlm.config.text_config.hidden_size)

        # Freeze vision encoder & most LLM layers; unfreeze connector + last K LLM layers
        for p in self.vlm.parameters():
            p.requires_grad = False
        for p in self.vlm.model.connector.parameters():
            p.requires_grad = True
        if unfreeze_last_k > 0:
            layers = self.vlm.model.text_model.layers
            for layer in layers[-unfreeze_last_k:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.vlm.model.text_model.norm.parameters():
                p.requires_grad = True

        # Pre-tokenize all task prompts with padding -> (T_tasks, L)
        t_out = self.tok(task_prompts, return_tensors="pt", padding=True)
        self.register_buffer("prompts_ids", t_out["input_ids"].to(device))
        self.register_buffer("prompts_mask", t_out["attention_mask"].to(device))

        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        ).to(device)

        self.vlm_proj = nn.Sequential(
            nn.Linear(self.vlm_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        ).to(device)

        self.action_head = nn.Sequential(
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, self.out_dim),
        ).to(device)

        self.log_std = nn.Parameter(
            torch.full((self.out_dim,), float(torch.log(torch.tensor(init_std))), device=device)
        )

    def encode_vlm(self, rgb_u8: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B = rgb_u8.shape[0]
        x = rgb_u8.to(torch.float32) / 255.0
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = ((x - 0.5) / 0.5).to(torch.bfloat16)

        with torch.no_grad():
            vis_out = self.vlm.model.vision_model(pixel_values=x).last_hidden_state
        img_emb = self.vlm.model.connector(vis_out)

        ids = self.prompts_ids[task_id]      # (B, L)
        tmask = self.prompts_mask[task_id]   # (B, L)
        with torch.no_grad():
            txt_emb = self.vlm.model.text_model.embed_tokens(ids)
        fused = torch.cat([img_emb, txt_emb], dim=1)
        amask = torch.cat(
            [torch.ones((B, img_emb.shape[1]), dtype=tmask.dtype, device=tmask.device), tmask], dim=1
        )
        h = self.vlm.model.text_model(inputs_embeds=fused, attention_mask=amask).last_hidden_state
        # Mean-pool over valid tokens
        amask_f = amask.unsqueeze(-1).to(h.dtype)
        pooled = (h * amask_f).sum(dim=1) / amask_f.sum(dim=1).clamp(min=1.0)
        return pooled.to(torch.float32)

    def forward_from_vfeat(self, vfeat: torch.Tensor, obs_norm: torch.Tensor):
        h = torch.cat([self.vlm_proj(vfeat), self.obs_enc(obs_norm)], dim=-1)
        mean = self.action_head(h).view(-1, self.chunk_size, self.act_dim)
        std = torch.exp(torch.clamp(self.log_std, -6.5, -0.3)).view(1, self.chunk_size, self.act_dim).expand_as(mean)
        return mean, std

    def forward(self, rgb_u8: torch.Tensor, obs_norm: torch.Tensor, task_id: torch.Tensor):
        vfeat = self.encode_vlm(rgb_u8, task_id)
        return self.forward_from_vfeat(vfeat, obs_norm)

    def sample_chunk(self, rgb_u8: torch.Tensor, obs_norm: torch.Tensor, task_id: torch.Tensor, deterministic: bool = False):
        mean, std = self.forward(rgb_u8, obs_norm, task_id)
        if deterministic:
            return mean, torch.zeros(mean.shape[0], device=mean.device), mean, std
        dist = Normal(mean, std)
        raw = dist.sample()
        logp = dist.log_prob(raw).sum(dim=(-1, -2))
        return raw, logp, mean, std
