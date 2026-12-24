"""E10: capacity curve for multiple targets per (source, type).

M = 1..4 valid targets per row, top_m=4.  'both' trains the shared operator on
all M; 'single' trains only target 0 and adds targets 1..M-1 at test time via
local inference learning.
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

from src.tasks import make_circular_embeddings, _split_by_source_per_type  # noqa: E402
from src.tlan_shared import TypedGatedAttention  # noqa: E402

SHIFT_SETS = [
    [1, 2, 3, 5],
    [7, 11, 13, 17],
    [19, 23, 27, 29],
    [6, 10, 14, 18],
    [4, 8, 12, 16],
    [9, 15, 21, 25],
    [20, 22, 24, 26],
    [28, 30, 31, 27],
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_task(n, k, m, test_frac, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    targets = torch.zeros(n, k, m, dtype=torch.long)
    for mi in range(m):
        for ki in range(k):
            for i in range(n):
                targets[i, ki, mi] = (i + SHIFT_SETS[mi][ki]) % n
    test_mask = _split_by_source_per_type(n, k, test_frac, g)
    return targets, ~test_mask, test_mask


def pairs(targets, mask):
    idx = mask.nonzero(as_tuple=False)
    s, t = idx[:, 0], idx[:, 1]
    return s, t, targets[s, t]


def metrics(p, pos):
    if p.numel() == 0:
        return {"pos_mass": None, "all_topM": None, "top1_hit": None, "avg_target_p": None}
    B, M = pos.shape
    with torch.no_grad():
        pp = p[torch.arange(B)[:, None], pos]
        pos_mass = pp.sum(dim=1).mean()
        topM = p.topk(k=M, dim=-1).indices
        all_in = torch.ones(B, dtype=torch.bool)
        for mi in range(M):
            all_in &= (topM == pos[:, mi : mi + 1]).any(dim=1)
        top1 = (p.argmax(dim=-1)[:, None] == pos).any(dim=1)
    return {
        "pos_mass": float(pos_mass),
        "all_topM": float(all_in.float().mean()),
        "top1_hit": float(top1.float().mean()),
        "avg_target_p": float(pp.mean()),
    }


def eval_pairs(model, s, t, pos, use_local=False):
    with torch.no_grad():
        p, _ = model(s, t, use_h=False, use_local=use_local, top_m=model.top_m)
    return metrics(p, pos)


def train(model, s, t, pos, epochs, lr, train_single):
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    final = None
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        pp = p[torch.arange(p.shape[0])[:, None], pos]
        loss = -(torch.log(pp[:, 0] + 1e-8).mean() if train_single else torch.log(pp + 1e-8).mean())
        loss.backward()
        opt.step()
        final = float(loss.item())
    return final


def run(args):
    set_seed(args.seed)
    n, k, m = args.n_concepts, args.n_types, args.n_targets
    if args.top_m > 0 and m > args.top_m:
        raise ValueError("n_targets must be <= top_m")
    targets, train_mask, test_mask = make_task(n, k, m, args.test_frac, args.seed + 2024)
    ts, tt, tpos = pairs(targets, train_mask)
    es, et, epos = pairs(targets, test_mask)
    emb = make_circular_embeddings(n, dim=args.embedding_dim)
    model = TypedGatedAttention(
        n_concepts=n, n_types=k, embeddings=emb,
        theta=args.theta, temperature=args.temperature,
        top_m=None if args.top_m <= 0 else int(args.top_m),
        use_h=False, use_local_learning=True, use_bias=False,
        local_rule="delta", trace_mode="timer", seed=args.seed,
    )
    model.zero_h(); model.zero_local()
    out = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_targets": m,
        "n_parameters": sum(p.numel() for p in model.parameters()),
    }
    out["train_nll"] = train(model, ts, tt, tpos, args.epochs, args.lr, train_single=args.train_single)
    model.zero_h(); model.zero_local()
    out["train_eval"] = eval_pairs(model, ts, tt, tpos)
    out["test_static"] = eval_pairs(model, es, et, epos)
    y = torch.zeros(es.numel(), n)
    y[torch.arange(es.numel())[:, None], epos] = 1.0 / float(m)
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
    p.add_argument("--n_targets", type=int, default=2)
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
