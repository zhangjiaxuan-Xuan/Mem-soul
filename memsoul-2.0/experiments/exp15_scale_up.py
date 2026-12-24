"""E15: Level-1.5 scale-up for construction B.

Generalizes the cyclic typed-association task to:
  - N up to 128, K up to 16, d up to 32
  - M targets per (source, type), up to 8
  - train/test split by source, multi-positive shared training
  - local delta inference learning (target distribution uniform over M positives)

Shifts for type k, target m are base_shift[k] + m (mod N), with
base_shift[k] = 2*k + 1.  This keeps the M targets distinct per type.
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_task(n, k, m, test_frac, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    base = (torch.arange(k) * 2 + 1).long()  # (K,)
    shifts = (base[:, None] + torch.arange(m)[None, :]) % n  # (K,M)
    targets = torch.empty(n, k, m, dtype=torch.long)
    for i in range(n):
        for ki in range(k):
            for mi in range(m):
                targets[i, ki, mi] = (i + shifts[ki, mi]) % n
    test_mask = _split_by_source_per_type(n, k, test_frac, g)
    return targets, ~test_mask, test_mask, shifts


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


def train(model, s, t, pos, epochs, lr, single):
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    final = None
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        pp = p[torch.arange(p.shape[0])[:, None], pos]
        loss = -(torch.log(pp[:, 0] + 1e-8).mean() if single else torch.log(pp + 1e-8).mean())
        loss.backward()
        opt.step()
        final = float(loss.item())
    return final


def run(args):
    set_seed(args.seed)
    n, k, d, m = args.n_concepts, args.n_types, args.embedding_dim, args.n_targets
    targets, train_mask, test_mask, shifts = make_task(n, k, m, args.test_frac, args.seed + 2024)
    ts, tt, tpos = pairs(targets, train_mask)
    es, et, epos = pairs(targets, test_mask)
    emb = make_circular_embeddings(n, dim=d)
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
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "n_train": int(ts.numel()),
        "n_test": int(es.numel()),
    }
    out["train_nll"] = train(model, ts, tt, tpos, args.epochs, args.lr, single=(m == 1))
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
    p.add_argument("--n_targets", type=int, default=1)
    p.add_argument("--embedding_dim", type=int, default=8)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--trials", type=int, default=20)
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
