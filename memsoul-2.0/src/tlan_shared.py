"""Construction B: typed gated attention with a shared operator + local memory.

Fixed concept embeddings E.  For each type k a shared bilinear operator A_k
produces a score E_source^T A_k E_target; a shared bias is added.  On top of
this shared, backprop-initialized operator sit:

  local[source, type, target] : slow local correction (inference-time learning)
  h[source, type, target]     : fast activation trace (decay/reset)

The shared operator can generalize across sources/types; local corrections
allow inference-time learning of new associations/exceptions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TypedGatedAttention(nn.Module):
    def __init__(
        self,
        n_concepts: int,
        n_types: int,
        embeddings: torch.Tensor,
        theta: float = 0.5,
        temperature: float = 0.2,
        top_m: int | None = 4,
        lambda_h: float = 0.9,
        eta_r: float = 0.2,
        use_h: bool = True,
        use_local_learning: bool = True,
        use_bias: bool = True,
        local_rule: str = "delta",
        trace_mode: str = "timer",
        tie_types: bool = False,
        init_std: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if embeddings.shape[0] != n_concepts:
            raise ValueError("embeddings must have shape (n_concepts, dim)")
        self.n_concepts = int(n_concepts)
        self.n_types = int(n_types)
        self.theta = float(theta)
        self.temperature = float(temperature)
        self.top_m = top_m
        self.lambda_h = float(lambda_h)
        self.eta_r = float(eta_r)
        self.use_h = bool(use_h)
        self.use_local_learning = bool(use_local_learning)
        self.use_bias = bool(use_bias)
        self.local_rule = str(local_rule)
        self.trace_mode = str(trace_mode)
        self.tie_types = bool(tie_types)
        self.dim = int(embeddings.shape[1])

        self.register_buffer("E", embeddings.detach().clone().float())
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(int(seed))
        self.A = nn.Parameter(
            torch.randn(self.n_types, self.dim, self.dim, generator=g) * float(init_std)
        )
        self.bias = nn.Parameter(torch.zeros(self.n_types, self.n_concepts))
        self.register_buffer(
            "local", torch.zeros(self.n_concepts, self.n_types, self.n_concepts)
        )
        self.register_buffer(
            "h", torch.zeros(self.n_concepts, self.n_types, self.n_concepts)
        )

    # ------------------------------------------------------------------
    def shared_logits(self, source: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        E_s = self.E[source]                      # (B, d)
        if self.tie_types:
            A_t = self.A[0].unsqueeze(0).expand(source.numel(), -1, -1)
        else:
            A_t = self.A[type_idx]                # (B, d, d)
        q = torch.bmm(E_s.unsqueeze(1), A_t).squeeze(1)  # (B, d)
        shared = q @ self.E.T                     # (B, N)
        if self.use_bias:
            if self.tie_types:
                shared = shared + self.bias[0].unsqueeze(0)
            else:
                shared = shared + self.bias[type_idx]
        return shared

    def forward(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        use_h: bool | None = None,
        use_local: bool = True,
        top_m="default",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source.dim() != 1 or type_idx.dim() != 1 or source.shape != type_idx.shape:
            raise ValueError("source and type_idx must be 1-D tensors of the same shape")
        logits = self.shared_logits(source, type_idx)
        if use_local:
            logits = logits + self.local[source, type_idx]
        if use_h is None:
            use_h = self.use_h
        if use_h:
            logits = logits + self.h[source, type_idx]

        gate = torch.sigmoid((logits - self.theta) / self.temperature)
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
            if self.trace_mode == "timer":
                self.h[source, type_idx, target] = float(value)
            elif self.trace_mode == "leaky":
                self.h[source, type_idx, target] = (
                    self.lambda_h * self.h[source, type_idx, target]
                    + (1.0 - self.lambda_h) * float(value)
                ).clamp_(min=0.0, max=1.0)
            else:
                raise ValueError(f"unknown trace_mode: {self.trace_mode}")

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
        if self.local_rule == "delta":
            delta = y - p
        elif self.local_rule == "hebbian":
            delta = y
        else:
            raise ValueError(f"unknown local_rule: {self.local_rule}")
        for b in range(source.numel()):
            s = int(source[b])
            t = int(type_idx[b])
            self.local[s, t] = self.local[s, t] + eta * delta[b].detach()
        return delta.detach()

    @torch.no_grad()
    def local_update_dist(self, source, type_idx, target_dist, eta: float | None = None) -> torch.Tensor:
        """Multi-target local delta update; target_dist is (B, N) and row-normalized."""
        if not self.use_local_learning:
            return torch.zeros_like(target_dist)
        eta = self.eta_r if eta is None else float(eta)
        p, _ = self.forward(source, type_idx, use_h=False, use_local=True)
        delta = target_dist - p
        for b in range(source.numel()):
            s = int(source[b])
            t = int(type_idx[b])
            self.local[s, t] = self.local[s, t] + eta * delta[b].detach()
        return delta.detach()

    @torch.no_grad()
    def ablate_pairs(self, pairs: list[tuple[int, int, int]], reset_local: bool = True, reset_h: bool = True) -> None:
        for s, t, j in pairs:
            if reset_local:
                self.local[s, t, j] = 0.0
            if reset_h and self.use_h:
                self.h[s, t, j] = 0.0

    @torch.no_grad()
    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            "A": self.A.detach().clone(),
            "bias": self.bias.detach().clone(),
            "local": self.local.detach().clone(),
            "h": self.h.detach().clone(),
        }
