"""Construction B-MH: typed multi-head gated attention.

Fixed concept embeddings E.  For each type k and head h, a shared bilinear
operator A[k,h] produces attention logits.  A source/type-conditioned router
alpha[b,h] mixes the per-head activation gates.  Per-head local corrections
and fast traces sit on top of the shared operator.

With n_heads=1 this reduces to construction B (up to an irrelevant U).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TypedMultiHeadGatedAttention(nn.Module):
    def __init__(
        self,
        n_concepts: int,
        n_types: int,
        embeddings: torch.Tensor,
        n_heads: int = 4,
        theta: float = 0.5,
        temperature: float = 0.2,
        top_m: int | None = 4,
        lambda_h: float = 0.9,
        eta_r: float = 0.2,
        use_h: bool = True,
        use_local_learning: bool = True,
        use_bias: bool = False,
        tie_types: bool = False,
        share_A: bool = False,
        type_router: bool = False,
        hard_router: bool = False,
        init_std: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if embeddings.shape[0] != n_concepts:
            raise ValueError("embeddings must have shape (n_concepts, dim)")
        self.n_concepts = int(n_concepts)
        self.n_types = int(n_types)
        self.n_heads = int(n_heads)
        self.dim = int(embeddings.shape[1])
        self.theta = float(theta)
        self.temperature = float(temperature)
        self.top_m = top_m
        self.lambda_h = float(lambda_h)
        self.eta_r = float(eta_r)
        self.use_h = bool(use_h)
        self.use_local_learning = bool(use_local_learning)
        self.use_bias = bool(use_bias)
        self.tie_types = bool(tie_types)
        self.share_A = bool(share_A)
        self.type_router = bool(type_router)
        self.hard_router = bool(hard_router)

        self.register_buffer("E", embeddings.detach().clone().float())
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(int(seed))
        self.A = nn.Parameter(
            torch.randn(
                self.n_types, self.n_heads, self.dim, self.dim, generator=g
            )
            * float(init_std)
        )
        self.U = nn.Parameter(
            torch.randn(self.n_types, self.n_heads, self.dim, generator=g)
            * float(init_std)
        )
        if self.hard_router:
            self.router = nn.Parameter(
                torch.randn(self.n_types, self.n_heads, generator=g) * 0.1
            )
        else:
            self.router = nn.Parameter(torch.zeros(self.n_types, self.n_heads))
        self.bias = nn.Parameter(
            torch.zeros(self.n_types, self.n_heads, self.n_concepts)
        )
        self.register_buffer(
            "local",
            torch.zeros(self.n_concepts, self.n_types, self.n_heads, self.n_concepts),
        )
        self.register_buffer(
            "h",
            torch.zeros(self.n_concepts, self.n_types, self.n_heads, self.n_concepts),
        )

    def head_weights(self, source: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        if self.type_router:
            logits = self.router[type_idx]
        else:
            E_s = self.E[source]  # (B,d)
            if self.tie_types:
                U_t = self.U[0].unsqueeze(0).expand(source.numel(), -1, -1)
            else:
                U_t = self.U[type_idx]  # (B,H,d)
            logits = torch.einsum("bd,bhd->bh", E_s, U_t)
        if self.hard_router:
            probs = torch.softmax(logits, dim=-1)
            idx = probs.argmax(dim=-1, keepdim=True)
            hard = torch.zeros_like(probs)
            hard.scatter_(-1, idx, 1.0)
            # straight-through hard routing
            return hard - probs.detach() + probs
        return torch.softmax(logits, dim=-1)

    def _head_gates(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        use_h: bool | None,
        use_local: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E_s = self.E[source]  # (B,d)
        if self.tie_types or self.share_A:
            A_t = self.A[0].unsqueeze(0).expand(source.numel(), -1, -1, -1)
            bias_t = self.bias[0].unsqueeze(0).expand(source.numel(), -1, -1)
        else:
            A_t = self.A[type_idx]  # (B,H,d,d)
            bias_t = self.bias[type_idx]  # (B,H,N)
        q = torch.einsum("bd,bhde->bhe", E_s, A_t)  # (B,H,d)
        shared = torch.einsum("bhd,nd->bhn", q, self.E)  # (B,H,N)
        if self.use_bias:
            shared = shared + bias_t
        logits = shared
        if use_local:
            logits = logits + self.local[source, type_idx]
        if use_h is None:
            use_h = self.use_h
        if use_h:
            logits = logits + self.h[source, type_idx]
        gate = torch.sigmoid((logits - self.theta) / self.temperature)
        return gate, logits

    def forward(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        use_h: bool | None = None,
        use_local: bool = True,
        top_m="default",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_gate, _ = self._head_gates(source, type_idx, use_h=use_h, use_local=use_local)
        alpha = self.head_weights(source, type_idx)  # (B,H)
        gate = torch.einsum("bh,bhn->bn", alpha, head_gate)  # (B,N)
        m = self.top_m if top_m == "default" else top_m
        if m is not None and m < self.n_concepts:
            m = max(1, int(m))
            _, idx = torch.topk(gate, k=m, dim=-1)
            mask = torch.zeros_like(gate)
            mask.scatter_(1, idx, 1.0)
            gate = gate * mask
        p = gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)
        return p, gate

    # ------------------------------------------------------------------
    @torch.no_grad()
    def decay_h(self, steps: int = 1) -> None:
        if self.use_h:
            self.h.mul_(self.lambda_h ** int(steps))
            self.h.clamp_(min=0.0)

    @torch.no_grad()
    def reset_h(self, source, type_idx, target, value: float = 1.0) -> None:
        if self.use_h:
            self.h[source, type_idx, :, target] = float(value)

    @torch.no_grad()
    def zero_h(self) -> None:
        self.h.zero_()

    @torch.no_grad()
    def zero_local(self) -> None:
        self.local.zero_()

    @torch.no_grad()
    def local_update(self, source, type_idx, target, eta: float | None = None) -> torch.Tensor:
        if not self.use_local_learning:
            return torch.zeros_like(source, dtype=torch.float32)
        eta = self.eta_r if eta is None else float(eta)
        p, _ = self.forward(source, type_idx, use_h=False, use_local=True)
        y = F.one_hot(target, num_classes=self.n_concepts).to(p.dtype)
        delta = y - p
        alpha = self.head_weights(source, type_idx)  # (B,H)
        for b in range(source.numel()):
            s = int(source[b])
            t = int(type_idx[b])
            for h in range(self.n_heads):
                self.local[s, t, h] = self.local[s, t, h] + eta * alpha[b, h] * delta[b].detach()
        return delta.detach()

    @torch.no_grad()
    def ablate_pairs(self, pairs: list[tuple[int, int, int]], reset_local: bool = True, reset_h: bool = True) -> None:
        for s, t, j in pairs:
            if reset_local:
                self.local[s, t, :, j] = 0.0
            if reset_h and self.use_h:
                self.h[s, t, :, j] = 0.0

    @torch.no_grad()
    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            "A": self.A.detach().clone(),
            "U": self.U.detach().clone(),
            "bias": self.bias.detach().clone(),
            "local": self.local.detach().clone(),
            "h": self.h.detach().clone(),
        }
