"""E9: multi-target interference task for construction B.

Each (source, type) has TWO valid targets (two cyclic shifts).  The shared
operator is trained with a multi-positive objective; test sources are held out.
Local inference learning uses a normalized two-target distribution.

Metrics: positive mass (p1+p2), both positives in top-2, top-1 hit, local
learning curves.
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
    _split_by_source_per_type,
)
from src.tlan_shared import TypedGatedAttention  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_multitarget_task(n_concepts, n_types, shifts1, shifts2, test_frac, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    N, K = n_concepts, n_types
    targets = torch.zeros(N, K, 2, dtype=torch.long)
    for i in range(N):
        for k in range(K):
            targets[i, k, 0] = (i + shifts1[k]) % N
            targets[i, k, 1] = (i + shifts2[k]) % N
    test_mask = _split_by_source_per_type(N, K, test_frac, g)
    return targets, ~test_mask, test_mask


def pairs_from_mask(targets, mask):
    idx = mask.nonzero(as_tuple=False)
    s = idx[:, 0]
    t = idx[:, 1]
    pos = targets[s, t]  # (B,2)
    return s, t, pos


def multi_metrics(p: torch.Tensor, pos: torch.Tensor) -> dict:
    if p.numel() == 0:
        return {"pos_mass": None, "both_top2": None, "top1_hit": None, "avg_target_p": None}
    with torch.no_grad():
        p1 = p[torch.arange(p.shape[0]), pos[:, 0]]
        p2 = p[torch.arange(p.shape[0]), pos[:, 1]]
        top2 = p.topk(k=2, dim=-1).indices
        both = ((top2 == pos[:, :1]).any(dim=-1) & (top2 == pos[:, 1:2]).any(dim=-1)).float().mean()
        top1 = (p.argmax(dim=-1) == pos[:, 0]) | (p.argmax(dim=-1) == pos[:, 1])
    return {
        "pos_mass": float((p1 + p2).mean()),
        "both_top2": float(both.item()),
        "top1_hit": float(top1.float().mean()),
        "avg_target_p": float(((p1 + p2) / 2).mean()),
    }


def eval_pairs(model, s, t, pos, use_local: bool = False) -> dict:
    with torch.no_grad():
        p, _ = model(s, t, use_h=False, use_local=use_local, top_m=model.top_m)
    return multi_metrics(p, pos)


def train(model, s, t, pos, epochs: int, lr: float, train_single: bool = False) -> float:
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    final = None
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        p1 = p[torch.arange(p.shape[0]), pos[:, 0]]
        p2 = p[torch.arange(p.shape[0]), pos[:, 1]]
        if train_single:
            loss = -torch.log(p1 + 1e-8).mean()
        else:
            loss = -0.5 * (torch.log(p1 + 1e-8) + torch.log(p2 + 1e-8)).mean()
        loss.backward()
        opt.step()
        final = float(loss.item())
    return final


def target_distribution(pos, n_concepts):
    y = torch.zeros(pos.shape[0], n_concepts)
    y[torch.arange(pos.shape[0]), pos[:, 0]] = 0.5
    y[torch.arange(pos.shape[0]), pos[:, 1]] = 0.5
    return y


def run(args) -> dict:
    set_seed(args.seed)
    N, K = args.n_concepts, args.n_types
    targets, train_mask, test_mask = make_multitarget_task(
        N, K, args.shifts1, args.shifts2, args.test_frac, args.seed + 2024
    )
    ts, tt, tpos = pairs_from_mask(targets, train_mask)
    es, et, epos = pairs_from_mask(targets, test_mask)
    emb = make_circular_embeddings(N, dim=args.embedding_dim)
    model = TypedGatedAttention(
        n_concepts=N, n_types=K, embeddings=emb,
        theta=args.theta, temperature=args.temperature,
        top_m=None if args.top_m <= 0 else int(args.top_m),
        use_h=False, use_local_learning=True, use_bias=False,
        local_rule="delta", trace_mode="timer", seed=args.seed,
    )
    model.zero_h(); model.zero_local()
    out = {"seed": args.seed, "config": vars(args).copy(), "n_parameters": sum(p.numel() for p in model.parameters())}
    out["train_nll"] = train(model, ts, tt, tpos, args.epochs, args.lr, train_single=args.train_single)
    model.zero_h(); model.zero_local()
    out["train_eval"] = eval_pairs(model, ts, tt, tpos)
    out["test_static"] = eval_pairs(model, es, et, epos)
    y = target_distribution(epos, N)
    curve = []
    for trial in range(1, args.trials + 1):
        model.local_update_dist(es, et, y)
        curve.append({"trial": trial, **eval_pairs(model, es, et, epos, use_local=True)})
    out["learning_curve"] = curve
    out["test_local"] = eval_pairs(model, es, et, epos, use_local=True)
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=32)
    p.add_argument("--n_types", type=int, default=4)
    p.add_argument("--shifts1", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--shifts2", type=int, nargs="+", default=[7, 11, 13, 17])
    p.add_argument("--embedding_dim", type=int, default=8)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--train_single", action="store_true", default=False)
    p.add_argument("--output", default="")
    return p


def main():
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
