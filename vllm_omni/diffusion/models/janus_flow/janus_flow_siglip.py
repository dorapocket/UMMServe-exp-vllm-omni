# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SigLIP ViT understanding encoder for JanusFlow (byte-faithful port).

Ports the reference ``janus/janusflow/models/siglip_vit.py`` VisionTransformer
(config ``siglip_large_patch16_384``) MINUS the unused ``attn_pool`` head —
understanding uses ``ignore_head=True`` so ``forward`` returns
``forward_features`` (576 patch tokens after the final LayerNorm), and the
``vision_und_enc_model.vision_tower.attn_pool.*`` checkpoint weights are
skipped on load. Fully self-contained (timm's ``PatchEmbed`` / ``Mlp`` are
inlined with checkpoint-compatible parameter names).

Geometry: image 384, patch 16 -> 24x24 = 576 patches; embed_dim 1024,
depth 24, heads 16 (head_dim 64), mlp_ratio 4, LayerNorm eps 1e-6, GELU,
SDPA attention, NO class token / qk_norm / LayerScale / pre-norm.

Checkpoint tensor prefix (verified against JanusFlow-1.3B safetensors):
``vision_und_enc_model.vision_tower.{pos_embed, patch_embed.proj,
blocks.N.{norm1, attn.qkv, attn.proj, norm2, mlp.fc1, mlp.fc2}, norm}``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """timm-compatible patch embedding (parameter name: ``proj``)."""

    def __init__(self, img_size=384, patch_size=16, in_chans=3, embed_dim=1024, bias=True):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias)

    def forward(self, x):
        x = self.proj(x)  # (B, C, H/p, W/p)
        return x.flatten(2).transpose(1, 2)  # (B, N, C)


class Mlp(nn.Module):
    """timm-compatible MLP (parameter names: ``fc1`` / ``fc2``)."""

    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim=1024, num_heads=16, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, heads, N, head_dim)
        x = F.scaled_dot_product_attention(q, k, v)  # default scale 1/sqrt(head_dim)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim=1024, num_heads=16, mlp_ratio=4.0, eps=1e-6):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SigLIPVisionTransformer(nn.Module):
    """The reference ``VisionTransformer`` (understanding subset).

    ``forward`` is equivalent to the reference ``forward_features``.
    """

    def __init__(
        self,
        img_size=384,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        eps=1e-6,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim, bias=True
        )
        num_patches = self.patch_embed.num_patches  # 576
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, eps) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=eps)

    def forward(self, x):
        x = self.patch_embed(x)  # (B, 576, 1024)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)  # (B, 576, 1024)


class CLIPVisionTower(nn.Module):
    """Reference ``CLIPVisionTower`` (siglip branch, select_feature='same',
    select_layer=-1, image_norm=None). forward(images (B,3,384,384)) -> (B,576,1024)."""

    def __init__(self, **params):
        super().__init__()
        self.vision_tower = SigLIPVisionTransformer(img_size=int(params.get("image_size", 384)))

    def forward(self, images):
        return self.vision_tower(images)  # (B, 576, 1024)


__all__ = ["CLIPVisionTower", "SigLIPVisionTransformer"]
