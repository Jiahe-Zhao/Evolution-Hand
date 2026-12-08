"""Lightweight SmolVLM2-500M + Stochastic Action-Chunk VLA for SFT & Online Chunk-GRPO."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from transformers import AutoTokenizer, AutoModelForImageTextToText


class SmolVLAChunkPolicy(nn.Module):
    """SmolVLM2-500M backbone + Proprio/Tactile fusion + Stochastic Action-Chunk Head (H=8)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        chunk_size: int = 8,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        prompt: str = "Slide the latch bolt open and lift the box lid smoothly.",
        unfreeze_last_k: int = 2,
        init_std: float = 0.12,
        device: str = "cuda:0",
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.chunk_size = int(chunk_size)
        self.out_dim = self.chunk_size * self.act_dim
        self.device_str = device

        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.vlm = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        self.img_size = int(self.vlm.config.vision_config.image_size)  # 512
        self.vlm_dim = int(self.vlm.config.text_config.hidden_size)    # 960

        # Freeze entire VLM first, then unfreeze connector + last K text layers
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

        # Pre-tokenize fixed task instruction
        t_out = self.tok([prompt], return_tensors="pt")
        self.register_buffer("prompt_ids", t_out["input_ids"].to(device))
        self.register_buffer("prompt_mask", t_out["attention_mask"].to(device))

        # Proprio + Tactile encoder (FP32 for precise control)
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        ).to(device)

        # Action Chunk Expert (fuses 960D VLM feat + 256D proprio/tactile -> H * act_dim)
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

    def encode_vlm(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        """rgb_u8: (B, 3, H, W) uint8 on GPU -> (B, 960) float32 feature."""
        B = rgb_u8.shape[0]
        x = rgb_u8.to(torch.float32) / 255.0
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5  # SigLIP / SmolVLM2 [-1, 1] normalization
        x = x.to(torch.bfloat16)

        with torch.no_grad():
            vis_out = self.vlm.model.vision_model(pixel_values=x).last_hidden_state
        img_emb = self.vlm.model.connector(vis_out)

        ids = self.prompt_ids.expand(B, -1)
        tmask = self.prompt_mask.expand(B, -1)
        with torch.no_grad():
            txt_emb = self.vlm.model.text_model.embed_tokens(ids)
        fused = torch.cat([img_emb, txt_emb], dim=1)
        amask = torch.cat(
            [torch.ones((B, img_emb.shape[1]), dtype=tmask.dtype, device=tmask.device), tmask], dim=1
        )
        h = self.vlm.model.text_model(inputs_embeds=fused, attention_mask=amask).last_hidden_state
        return h.mean(dim=1).to(torch.float32)

    def forward(self, rgb_u8: torch.Tensor, obs_norm: torch.Tensor):
        v_feat = self.vlm_proj(self.encode_vlm(rgb_u8))
        o_feat = self.obs_enc(obs_norm)
        h = torch.cat([v_feat, o_feat], dim=-1)
        mean = self.action_head(h).view(-1, self.chunk_size, self.act_dim)
        std = torch.exp(torch.clamp(self.log_std, -3.5, -0.3)).view(1, self.chunk_size, self.act_dim).expand_as(mean)
        return mean, std

    def sample_chunk(self, rgb_u8: torch.Tensor, obs_norm: torch.Tensor, deterministic: bool = False):
        mean, std = self.forward(rgb_u8, obs_norm)
        if deterministic:
            return mean, torch.zeros(mean.shape[0], device=mean.device), mean, std
        dist = Normal(mean, std)
        raw = dist.sample()
        logp = dist.log_prob(raw).sum(dim=(-1, -2))
        return raw, logp, mean, std

    def eval_chunk(self, rgb_u8: torch.Tensor, obs_norm: torch.Tensor, raw_chunk: torch.Tensor):
        mean, std = self.forward(rgb_u8, obs_norm)
        dist = Normal(mean, std)
        logp = dist.log_prob(raw_chunk).sum(dim=(-1, -2))
        ent = dist.entropy().sum(dim=(-1, -2))
        return logp, ent, mean, std
