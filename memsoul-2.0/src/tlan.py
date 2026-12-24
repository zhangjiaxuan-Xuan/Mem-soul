"""Typed local activation network (construction A).

Each source concept x type has a local operator over downstream concepts:
  r[source, type, target] : slow resting state (learnable)
  h[source, type, target] : fast activation trace (stateful, decays)

Gate:
  G = sigmoid((r + h - theta) / temperature)
  p = normalized top-m gates (if top_m is set) or normalized gates.

Level-1 experiments only use fixed concepts / fixed representations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TLAN(nn.Module):
    def __init__(
        self,
        n_concepts: int,
        n_types: int,
        theta: float = 0.5,
        temperature: float = 0.2,
        top_m: int | None = 4,
        lambda_h: float = 0.9,
        eta_r: float = 0.2,
        use_h: bool = True,
        use_r_learning: bool = True,
        init: str = "zeros",
        init_std: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.n_types = int(n_types)
        self.theta = float(theta)
        self.temperature = float(temperature)
        self.top_m = top_m
        self.lambda_h = float(lambda_h)
        self.eta_r = float(eta_r)
        self.use_h = bool(use_h)
        self.use_r_learning = bool(use_r_learning)

        if init == "zeros":
            r = torch.zeros(self.n_concepts, self.n_types, self.n_concepts)
        elif init == "normal":
            g = torch.Generator()
            if seed is not None:
                g.manual_seed(int(seed))
            r = torch.randn(self.n_concepts, self.n_types, self.n_concepts, generator=g) * init_std
        else:
            raise ValueError(f"unknown init: {init}")

        self.r = nn.Parameter(r)
        self.register_buffer(
            "h", torch.zeros(self.n_concepts, self.n_types, self.n_concepts)
        )

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        use_h: bool | None = None,
        top_m: int | None = "default",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (p, gate) for a batch of (source, type) queries.

        source, type_idx: LongTensor of shape (B,).
        """
        if source.dim() != 1 or type_idx.dim() != 1 or source.shape != type_idx.shape:
            raise ValueError("source and type_idx must be 1-D tensors of the same shape")

        r_s = self.r[source, type_idx]  # (B, N)
        if use_h is None:
            use_h = self.use_h
        if use_h:
            h_s = self.h[source, type_idx]
            logits = r_s + h_s
        else:
            logits = r_s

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
    # fast trace
    # ------------------------------------------------------------------
    @torch.no_grad()
    def decay_h(self, steps: int = 1) -> None:
        if self.use_h:
            self.h.mul_(self.lambda_h ** int(steps))
            self.h.clamp_(min=0.0)

    @torch.no_grad()
    def reset_h(self, source: torch.Tensor, type_idx: torch.Tensor, target: torch.Tensor, value: float = 1.0) -> None:
        if self.use_h:
            self.h[source, type_idx, target] = float(value)

    @torch.no_grad()
    def zero_h(self) -> None:
        self.h.zero_()

    # ------------------------------------------------------------------
    # slow local learning
    # ------------------------------------------------------------------
    @torch.no_grad()
    def local_update(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        target: torch.Tensor,
        eta: float | None = None,
        use_h: bool = False,
    ) -> torch.Tensor:
        """Local delta update on the active source/type rows.

        r[s, t] <- r[s, t] + eta * (onehot(target) - p)
        Only the active source/type rows receive an update.
        """
        if not self.use_r_learning:
            return torch.zeros_like(source, dtype=torch.float32)
        eta = self.eta_r if eta is None else float(eta)
        p, _ = self.forward(source, type_idx, use_h=use_h)
        y = F.one_hot(target, num_classes=self.n_concepts).to(p.dtype)
        delta = y - p
        for b in range(source.numel()):
            s = int(source[b])
            t = int(type_idx[b])
            self.r[s, t] = self.r[s, t] + eta * delta[b].detach()
        return delta.detach()

    @torch.no_grad()
    def local_trial(
        self,
        source: torch.Tensor,
        type_idx: torch.Tensor,
        target: torch.Tensor,
        eta: float | None = None,
        use_h: bool = False,
        reset_h: bool = True,
    ) -> None:
        """One supervised local-learning trial (optionally reset fast trace)."""
        self.local_update(source, type_idx, target, eta=eta, use_h=use_h)
        if reset_h and self.use_h:
            self.reset_h(source, type_idx, target, 1.0)

    # ------------------------------------------------------------------
    # ablations / analysis helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def ablate_pairs(self, pairs: list[tuple[int, int, int]], reset_r: bool = True, reset_h: bool = True) -> None:
        for s, t, j in pairs:
            if reset_r:
                self.r[s, t, j] = 0.0
            if reset_h and self.use_h:
                self.h[s, t, j] = 0.0

    @torch.no_grad()
    def snapshot(self) -> dict[str, torch.Tensor]:
        return {"r": self.r.detach().clone(), "h": self.h.detach().clone()}
