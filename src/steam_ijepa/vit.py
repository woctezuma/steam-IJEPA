"""Minimal Vision Transformer compatible with official I-JEPA checkpoints.

Clean-room implementation written for this project. Parameter names and
shapes match the encoder state dicts published by Meta AI so that official
I-JEPA checkpoints can be loaded with ``load_state_dict(strict=True)``.

Unlike torchvision ViTs, I-JEPA encoders have no CLS token: the positional
embedding covers patch tokens only, and the forward pass returns every patch
token after the final layer norm.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

ARCH_CONFIGS: dict[str, dict[str, float | int]] = {
    "vit_tiny": {"embed_dim": 192, "depth": 12, "num_heads": 3, "mlp_ratio": 4.0},
    "vit_small": {"embed_dim": 384, "depth": 12, "num_heads": 6, "mlp_ratio": 4.0},
    "vit_base": {"embed_dim": 768, "depth": 12, "num_heads": 12, "mlp_ratio": 4.0},
    "vit_large": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "mlp_ratio": 4.0},
    "vit_huge": {"embed_dim": 1280, "depth": 32, "num_heads": 16, "mlp_ratio": 4.0},
    "vit_giant": {"embed_dim": 1408, "depth": 40, "num_heads": 16, "mlp_ratio": 48 / 11},
}


def _sincos_2d_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    """Build a 2D sine-cosine positional embedding for a square patch grid."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    half = embed_dim // 2
    omega = np.arange(half // 2, dtype=np.float64) / (half / 2.0)
    omega = 1.0 / 10000**omega
    coords = np.arange(grid_size, dtype=np.float64)
    out = np.einsum("m,d->md", coords, omega)
    emb_1d = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    emb_h = np.repeat(emb_1d[:, None, :], grid_size, axis=1)
    emb_w = np.repeat(emb_1d[None, :, :], grid_size, axis=0)
    emb = np.concatenate([emb_w, emb_h], axis=2)
    return emb.reshape(1, grid_size * grid_size, embed_dim).astype(np.float32)


class PatchEmbed(nn.Module):
    """Split an image into non-overlapping patches and project them."""

    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    """Multi-head self-attention with a fused QKV projection."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"embed_dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, qkv_bias: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT encoder returning patch tokens, as used by I-JEPA (no CLS token)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.pos_embed = nn.Parameter(
            torch.from_numpy(_sincos_2d_pos_embed(embed_dim, self.patch_embed.grid_size)),
            requires_grad=False,
        )
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, qkv_bias) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _pos_embed_for(self, num_patches: int, device: torch.device) -> torch.Tensor:
        pos_embed = self.pos_embed
        if pos_embed.shape[1] == num_patches:
            return pos_embed.to(device)
        grid = int(math.sqrt(pos_embed.shape[1]))
        new_grid = int(math.sqrt(num_patches))
        if grid * grid != pos_embed.shape[1] or new_grid * new_grid != num_patches:
            raise ValueError(f"Cannot interpolate positional embedding to {num_patches} patches")
        dim = pos_embed.shape[-1]
        pos_embed = pos_embed.reshape(1, grid, grid, dim).permute(0, 3, 1, 2)
        pos_embed = nn.functional.interpolate(pos_embed, size=(new_grid, new_grid), mode="bicubic")
        return pos_embed.permute(0, 2, 3, 1).reshape(1, num_patches, dim).to(device)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x)
        tokens = tokens + self._pos_embed_for(tokens.shape[1], x.device)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


def build_vit(arch: str, img_size: int = 224, patch_size: int = 16) -> VisionTransformer:
    """Instantiate a VisionTransformer for a named architecture."""
    if arch not in ARCH_CONFIGS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCH_CONFIGS)}")
    config = ARCH_CONFIGS[arch]
    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=int(config["embed_dim"]),
        depth=int(config["depth"]),
        num_heads=int(config["num_heads"]),
        mlp_ratio=float(config["mlp_ratio"]),
    )
