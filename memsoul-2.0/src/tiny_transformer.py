"""Tiny fixed-embedding Transformer/MoT-like block for Level-1.5 S3.

Input sequence is [source, type, readout]; token embeddings are fixed
(concept embeddings, type embeddings, readout vector, positional vectors).
Only attention/MLP/readout connection parameters are trained.

Variants: dense softmax attention, top-m sparse attention,
top-k mixture-of-experts MLP, or both.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_dim: int,
        top_m: int | None = None,
        n_experts: int = 0,
        top_k: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.top_m = top_m
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)

        self.ln1 = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model)
        self.ln2 = nn.LayerNorm(self.d_model)
        if self.n_experts > 0:
            self.router = nn.Linear(self.d_model, self.n_experts)
            self.experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.d_model, mlp_dim),
                        nn.GELU(),
                        nn.Linear(mlp_dim, self.d_model),
                    )
                    for _ in range(self.n_experts)
                ]
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.d_model, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, self.d_model),
            )

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_experts <= 0:
            return self.mlp(x)
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)
        n = x_flat.shape[0]
        logits = self.router(x_flat)
        probs = torch.softmax(logits, dim=-1)
        k = min(self.top_k, self.n_experts)
        topv, topi = probs.topk(k, dim=-1)
        topv = topv / (topv.sum(dim=-1, keepdim=True) + 1e-8)
        expert_outs = torch.stack([e(x_flat) for e in self.experts], dim=0)
        out = torch.zeros_like(x_flat)
        for j in range(k):
            e = topi[:, j]
            out += topv[:, j : j + 1] * expert_outs[e, torch.arange(n)]
        return out.reshape(B, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        z = self.ln1(x)
        q = self.q_proj(z).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        if self.top_m is not None and self.top_m < L:
            _, idx = attn.topk(k=int(self.top_m), dim=-1)
            mask = torch.zeros_like(attn)
            mask.scatter_(-1, idx, 1.0)
            attn = attn * mask
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        y = attn @ v
        y = y.transpose(1, 2).reshape(B, L, self.d_model)
        x = x + self.o_proj(y)
        x = x + self._mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(
        self,
        n_concepts: int,
        n_types: int,
        embeddings: torch.Tensor,
        n_heads: int = 4,
        mlp_dim: int = 64,
        n_layers: int = 1,
        top_m: int | None = None,
        n_experts: int = 0,
        top_k: int = 1,
        readout_index: int = 2,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.n_types = int(n_types)
        self.d_model = int(embeddings.shape[1])
        self.n_heads = int(n_heads)
        self.top_m = top_m
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.readout_index = int(readout_index)
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(int(seed))
        self.register_buffer("E", embeddings.detach().clone().float())
        self.register_buffer("type_emb", torch.randn(self.n_types, self.d_model, generator=g) * 0.5)
        self.register_buffer("readout", torch.randn(self.d_model, generator=g) * 0.5)
        pos = torch.zeros(3, self.d_model)
        for p in range(3):
            for i in range(self.d_model):
                freq = 1.0 / (10000.0 ** (i // 2 / max(1, self.d_model)))
                pos[p, i] = torch.sin(torch.tensor(p * freq)) if i % 2 == 0 else torch.cos(torch.tensor(p * freq))
        self.register_buffer("pos", pos)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    self.d_model, self.n_heads, mlp_dim,
                    top_m=top_m, n_experts=n_experts, top_k=top_k,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def forward(self, source: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        B = source.shape[0]
        x0 = self.E[source] + self.pos[0]
        x1 = self.type_emb[type_idx] + self.pos[1]
        x2 = self.readout.unsqueeze(0).expand(B, -1) + self.pos[2]
        x = torch.stack([x0, x1, x2], dim=1)
        for block in self.blocks:
            x = block(x)
        h = x[:, self.readout_index]
        return self.out_proj(h) @ self.E.T
