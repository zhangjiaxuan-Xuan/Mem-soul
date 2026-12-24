"""Synthetic typed association tasks for Level-1 experiments.

A task is a fixed concept set, a fixed set of association types, and one target
concept for each (source, type) pair.  Train/test split is by (source, type)
pair, so test associations are never seen during backprop initialization.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class TypedAssociationTask:
    n_concepts: int
    n_types: int
    targets: torch.Tensor          # (N, K) long
    train_mask: torch.Tensor       # (N, K) bool
    test_mask: torch.Tensor        # (N, K) bool

    def pairs(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = mask.nonzero(as_tuple=False)
        source = idx[:, 0]
        type_idx = idx[:, 1]
        target = self.targets[source, type_idx]
        return source, type_idx, target

    def train_pairs(self):
        return self.pairs(self.train_mask)

    def test_pairs(self):
        return self.pairs(self.test_mask)

    @property
    def n_train(self) -> int:
        return int(self.train_mask.sum().item())

    @property
    def n_test(self) -> int:
        return int(self.test_mask.sum().item())


def make_typed_association_task(
    n_concepts: int = 32,
    n_types: int = 4,
    test_frac: float = 0.3,
    seed: int = 0,
    forbid_self: bool = True,
) -> TypedAssociationTask:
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

    test_mask = torch.zeros(n_concepts, n_types, dtype=torch.bool)
    n_test_per_type = max(1, int(round(n_concepts * test_frac)))
    for k in range(n_types):
        perm = torch.randperm(n_concepts, generator=g)
        test_mask[perm[:n_test_per_type], k] = True
    train_mask = ~test_mask

    return TypedAssociationTask(
        n_concepts=n_concepts,
        n_types=n_types,
        targets=targets,
        train_mask=train_mask,
        test_mask=test_mask,
    )
