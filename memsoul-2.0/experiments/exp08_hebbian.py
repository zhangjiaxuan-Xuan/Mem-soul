"""E8: Hebbian / fast-weight linear associator baseline for construction B.

The shared operator A_k is set to the Hebbian outer-product sum over train
pairs (no gradient), then the same local correction mechanism is used.  This
isolates the choice of shared-operator learning rule: backprop-B vs
Hebbian/fast-weight-B.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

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


def metrics(p: torch.Tensor, target: torch.Tensor) -> dict:
    if p.numel() == 0:
        return {"accuracy": None, "target_p": None}
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        tp = p[torch.arange(p.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def eval_pairs(model, pairs, use_local: bool = False) -> dict:
    s, t, y = pairs
    with torch.no_grad():
        p, _ = model(s, t, use_h=False, use_local=use_local, top_m=model.top_m)
    return metrics(p, y)


def build_hebbian(model, task, scale: float, normalize_by_count: bool) -> None:
    E = model.E
    W = torch.zeros_like(model.A)
    s_all, t_all, y_all = task.train_pairs()
    for k in range(model.n_types):
        mask = t_all == k
        if not mask.any():
            continue
        src = s_all[mask]
        tgt = y_all[mask]
        # Linear associative map: source (query) x target (value)^T.
        # With score E_src^T A E_tgt this learns A ~ R_{-shift}.
        W[k] = torch.einsum("nd,ne->de", E[src], E[tgt])
        if normalize_by_count:
            W[k] = W[k] / float(mask.sum().item())
        W[k] = W[k] * float(scale)
    model.A.data.copy_(W)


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
    model = TypedGatedAttention(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        embeddings=emb,
        theta=args.theta,
        temperature=args.temperature,
        top_m=None if args.top_m <= 0 else int(args.top_m),
        use_h=False,
        use_local_learning=True,
        use_bias=False,
        local_rule="delta",
        trace_mode="timer",
        seed=args.seed,
    )
    build_hebbian(model, task, scale=args.scale, normalize_by_count=args.normalize_by_count)
    model.zero_h()
    model.zero_local()
    out = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_parameters": sum(p.numel() for p in model.parameters()),
    }
    out["one_hop_test"] = eval_pairs(model, task.test_inrule_pairs(), use_local=False)
    out["static"] = {
        "inrule": eval_pairs(model, task.test_inrule_pairs(), use_local=False),
        "exception": eval_pairs(model, task.test_exception_pairs(), use_local=False),
        "all": eval_pairs(model, task.test_pairs(), use_local=False),
    }
    curve = []
    for trial in range(1, args.trials + 1):
        s, t, y = task.test_pairs()
        model.local_update(s, t, y)
        curve.append({
            "trial": trial,
            "inrule": eval_pairs(model, task.test_inrule_pairs(), use_local=True),
            "exception": eval_pairs(model, task.test_exception_pairs(), use_local=True),
        })
    out["learning_curve"] = curve
    out["final"] = {
        "inrule": eval_pairs(model, task.test_inrule_pairs(), use_local=True),
        "exception": eval_pairs(model, task.test_exception_pairs(), use_local=True),
        "all": eval_pairs(model, task.test_pairs(), use_local=True),
    }
    return out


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
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--normalize_by_count", action="store_true", default=False)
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
