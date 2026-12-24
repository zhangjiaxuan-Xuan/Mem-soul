"""Synthetic typed association tasks for Level-1 experiments.

Two task families:
  random      : targets are independent random concepts per (source, type).
  structured  : targets follow a cyclic relation per type; held-out sources test
                whether a shared operator generalizes; an exception subset
                tests whether local inference learning can add new connections.

Train/test split is by (source, type) pair.  Exceptions are test-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class TypedAssociationTask:
    n_concepts: int
    n_types: int
    targets: torch.Tensor          # (N, K) long
    train_mask: torch.Tensor       # (N, K) bool
    test_mask: torch.Tensor        # (N, K) bool
    test_inrule_mask: Optional[torch.Tensor] = None
    test_exception_mask: Optional[torch.Tensor] = None

    def pairs(self, mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            raise ValueError("mask is None")
        idx = mask.nonzero(as_tuple=False)
        source = idx[:, 0]
        type_idx = idx[:, 1]
        target = self.targets[source, type_idx]
        return source, type_idx, target

    def train_pairs(self):
        return self.pairs(self.train_mask)

    def test_pairs(self):
        return self.pairs(self.test_mask)

    def test_inrule_pairs(self):
        mask = self.test_inrule_mask if self.test_inrule_mask is not None else self.test_mask
        return self.pairs(mask)

    def test_exception_pairs(self):
        if self.test_exception_mask is None:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )
        return self.pairs(self.test_exception_mask)

    @property
    def n_train(self) -> int:
        return int(self.train_mask.sum().item())

    @property
    def n_test(self) -> int:
        return int(self.test_mask.sum().item())


def _split_by_source_per_type(
    n_concepts: int,
    n_types: int,
    test_frac: float,
    g: torch.Generator,
) -> torch.Tensor:
    test_mask = torch.zeros(n_concepts, n_types, dtype=torch.bool)
    n_test_per_type = max(1, int(round(n_concepts * test_frac)))
    for k in range(n_types):
        perm = torch.randperm(n_concepts, generator=g)
        test_mask[perm[:n_test_per_type], k] = True
    return test_mask


def make_typed_association_task(
    n_concepts: int = 32,
    n_types: int = 4,
    test_frac: float = 0.3,
    seed: int = 0,
    forbid_self: bool = True,
) -> TypedAssociationTask:
    """Independent random target per (source, type)."""
    g = torch.Generator()
    g.manual_seed(int(seed))

    targets = torch.empty(n_concepts, n_types, dtype=torch.long)
    for i in range(n_concepts):
        for k in range(n_types):
            j = int(torch.randint(0, n_concepts, (1,), generator=g).item())
            if forbid_self and n_concepts > 1:
                while j == i:
                    j = int(torch.randint(0, n_concepts, (1,), generator=g).item())
            targets[i, k] = j

    test_mask = _split_by_source_per_type(n_concepts, n_types, test_frac, g)
    train_mask = ~test_mask
    return TypedAssociationTask(
        n_concepts=n_concepts,
        n_types=n_types,
        targets=targets,
        train_mask=train_mask,
        test_mask=test_mask,
        test_inrule_mask=test_mask.clone(),
        test_exception_mask=torch.zeros_like(test_mask),
    )


def make_structured_association_task(
    n_concepts: int = 32,
    n_types: int = 4,
    test_frac: float = 0.3,
    exception_frac: float = 0.5,
    seed: int = 0,
    shifts: tuple[int, ...] = (1, 2, 3, 5),
    forbid_self: bool = True,
) -> TypedAssociationTask:
    """Cyclic relation per type; held-out sources are in-rule or exceptions.

    For type k, the in-rule target of source i is (i + shifts[k]) mod N.
    For the exception subset of test sources, the target is replaced by a
    random concept (test-only); these must be learned by local inference
    learning rather than by the shared backprop-initialized operator.
    """
    if len(shifts) != n_types:
        raise ValueError("len(shifts) must equal n_types")
    g = torch.Generator()
    g.manual_seed(int(seed))

    targets = torch.empty(n_concepts, n_types, dtype=torch.long)
    for i in range(n_concepts):
        for k in range(n_types):
            targets[i, k] = (i + shifts[k]) % n_concepts

    test_mask = _split_by_source_per_type(n_concepts, n_types, test_frac, g)
    train_mask = ~test_mask

    exception_mask = torch.zeros(n_concepts, n_types, dtype=torch.bool)
    for k in range(n_types):
        test_sources = test_mask[:, k].nonzero(as_tuple=False).flatten()
        n_exc = max(0, int(round(test_sources.numel() * exception_frac)))
        if n_exc:
            perm = torch.randperm(test_sources.numel(), generator=g)
            exc_sources = test_sources[perm[:n_exc]]
            for i in exc_sources.tolist():
                j = int(torch.randint(0, n_concepts, (1,), generator=g).item())
                if forbid_self and n_concepts > 1:
                    while j == i or j == int(targets[i, k]):
                        j = int(torch.randint(0, n_concepts, (1,), generator=g).item())
                targets[i, k] = j
                exception_mask[i, k] = True

    inrule_mask = test_mask & ~exception_mask
    return TypedAssociationTask(
        n_concepts=n_concepts,
        n_types=n_types,
        targets=targets,
        train_mask=train_mask,
        test_mask=test_mask,
        test_inrule_mask=inrule_mask,
        test_exception_mask=exception_mask,
    )


def make_circular_embeddings(n_concepts: int, dim: int = 8) -> torch.Tensor:
    """Fixed circular embeddings with several harmonics, unit-normalized."""
    if dim < 2 or dim % 2 != 0:
        raise ValueError("dim must be even and >= 2")
    i = torch.arange(n_concepts, dtype=torch.float32)[:, None]
    harmonics = torch.arange(1, dim // 2 + 1, dtype=torch.float32)[None, :]
    angles = 2.0 * torch.pi * i * harmonics / float(n_concepts)
    emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)
    emb = emb / (emb.norm(dim=1, keepdim=True) + 1e-8)
    return emb
