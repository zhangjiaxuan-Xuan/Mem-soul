"""E5: structure scan for construction B.

Scans top-m sparsity, gate temperature/theta, and local update rule (delta vs
Hebbian).  For each config, trains B on one-hop cyclic relations, then reports:
  - one-hop test accuracy/target_p
  - static in-rule/exception accuracy/target_p
  - exception learning after local trials
  - 2-hop soft/hard composition accuracy
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks import (  # noqa: E402
    make_circular_embeddings,
    make_structured_association_task,
)
from src.tlan_shared import TypedGatedAttention  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_from_p(p: torch.Tensor, target: torch.Tensor) -> dict:
    if p.numel() == 0:
        return {"accuracy": None, "target_p": None}
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        tp = p[torch.arange(p.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def eval_pairs(model, pairs, use_h=False, use_local=False, top_m="default") -> dict:
    s, t, y = pairs
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=use_local, top_m=top_m)
    return metrics_from_p(p, y)


def eval_all(task, fn) -> dict:
    return {
        "inrule": fn(task.test_inrule_pairs()),
        "exception": fn(task.test_exception_pairs()),
        "all": fn(task.test_pairs()),
    }


def train_b(model, task, epochs: int, lr: float, weight_decay: float = 0.0) -> None:
    s, t, y = task.train_pairs()
    model.zero_h()
    model.zero_local()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def transition_matrix(model, k: int, top_m) -> torch.Tensor:
    n = model.n_concepts
    s = torch.arange(n)
    t = torch.full((n,), k, dtype=torch.long)
    with torch.no_grad():
        p, _ = model(s, t, use_h=False, use_local=False, top_m=top_m)
    return p.detach().clone()


def hard_from_soft(P: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(P)
    out[torch.arange(P.shape[0]), P.argmax(dim=1)] = 1.0
    return out


def compose(P, seq, sources, shifts) -> dict:
    n = P[0].shape[0]
    dist = torch.zeros(sources.numel(), n)
    dist[torch.arange(sources.numel()), sources] = 1.0
    for k in seq:
        dist = dist @ P[k]
    shift = sum(shifts[k] for k in seq) % n
    target = (sources + shift) % n
    return metrics_from_p(dist, target)


def run(args) -> dict:
    set_seed(args.seed)
    task = make_structured_association_task(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        test_frac=args.test_frac,
        exception_frac=args.exception_frac,
        seed=args.seed + 2024,
        shifts=tuple(args.shifts),
    )
    emb = make_circular_embeddings(args.n_concepts, dim=args.embedding_dim)
    top_m = None if args.top_m <= 0 else int(args.top_m)
    model = TypedGatedAttention(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        embeddings=emb,
        theta=args.theta,
        temperature=args.temperature,
        top_m=top_m,
        lambda_h=args.lambda_h,
        eta_r=args.eta_r,
        use_h=False,
        use_local_learning=True,
        use_bias=False,
        local_rule=args.local_rule,
        seed=args.seed,
    )
    result = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_parameters": sum(p.numel() for p in model.parameters()),
    }
    train_b(model, task, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay)
    model.zero_h()
    model.zero_local()
    result["one_hop_test"] = eval_pairs(model, task.test_inrule_pairs(), use_h=False, use_local=False)
    result["static"] = eval_all(task, lambda pairs: eval_pairs(model, pairs, use_h=False, use_local=False))

    # local inference learning on all test pairs
    for _ in range(args.trials):
        s, t, y = task.test_pairs()
        model.local_update(s, t, y)
    result["local"] = eval_all(task, lambda pairs: eval_pairs(model, pairs, use_h=False, use_local=True))
    model.zero_local()
    model.zero_h()

    # multi-hop composition from the shared operator
    P = [transition_matrix(model, k, top_m) for k in range(args.n_types)]
    P_hard = [hard_from_soft(p) for p in P]
    sources_by_type = {
        k: task.test_mask[:, k].nonzero(as_tuple=False).flatten()
        for k in range(args.n_types)
    }
    same2 = [(k, k) for k in range(args.n_types)]
    mixed2 = [(a, b) for a in range(args.n_types) for b in range(args.n_types) if a != b]

    def avg_compose(seqs, P_use):
        vals = [compose(P_use, seq, sources_by_type[seq[0]], tuple(args.shifts)) for seq in seqs]
        return {
            "accuracy": float(sum(v["accuracy"] for v in vals) / len(vals)),
            "target_p": float(sum(v["target_p"] for v in vals) / len(vals)),
        }

    result["compose_same2_soft"] = avg_compose(same2, P)
    result["compose_mixed2_soft"] = avg_compose(mixed2, P)
    result["compose_same2_hard"] = avg_compose(same2, P_hard)
    result["compose_mixed2_hard"] = avg_compose(mixed2, P_hard)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=32)
    p.add_argument("--n_types", type=int, default=4)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--exception_frac", type=float, default=0.5)
    p.add_argument("--shifts", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--embedding_dim", type=int, default=8)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lambda_h", type=float, default=0.9)
    p.add_argument("--eta_r", type=float, default=0.2)
    p.add_argument("--local_rule", default="delta", choices=["delta", "hebbian"])
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--output", default="")
    return p


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
