"""E11: TTT / Titans-like test-time fast-weight baseline.

Train B's shared A_k on one-hop train pairs.  At inference, add a per-type
fast-weight matrix F_k and update it by gradient on each test association:
  TTT   : F <- F - lr * grad
  Titans: F <- decay*F - lr * surprise * grad, surprise = 1 - p(target)
No local per-edge correction is used in this baseline.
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


def p_from_A(model, A_eff, s, t, top_m):
    E_s = model.E[s]
    A_t = A_eff[t]
    q = torch.bmm(E_s.unsqueeze(1), A_t).squeeze(1)
    logits = q @ model.E.T
    gate = torch.sigmoid((logits - model.theta) / model.temperature)
    if top_m is not None and top_m < model.n_concepts:
        _, idx = torch.topk(gate, k=int(top_m), dim=-1)
        mask = torch.zeros_like(gate)
        mask.scatter_(1, idx, 1.0)
        gate = gate * mask
    return gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)


def metrics(p, target):
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        tp = p[torch.arange(p.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def eval_pairs(model, F, pairs):
    s, t, y = pairs
    with torch.no_grad():
        A_eff = model.A.detach() + F.detach()
        p = p_from_A(model, A_eff, s, t, model.top_m)
    return metrics(p, y)


def train_shared(model, task, epochs, lr):
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def run(args):
    set_seed(args.seed)
    task = make_structured_association_task(
        n_concepts=args.n_concepts, n_types=args.n_types,
        test_frac=args.test_frac, exception_frac=args.exception_frac,
        seed=args.seed + 2024, shifts=tuple(args.shifts),
    )
    emb = make_circular_embeddings(args.n_concepts, dim=args.embedding_dim)
    model = TypedGatedAttention(
        n_concepts=args.n_concepts, n_types=args.n_types, embeddings=emb,
        theta=args.theta, temperature=args.temperature,
        top_m=args.top_m, use_h=False, use_local_learning=False,
        use_bias=False, seed=args.seed,
    )
    train_shared(model, task, args.epochs, args.lr)
    s_all, t_all, y_all = task.test_pairs()
    Ffast = torch.zeros(
        args.n_types, args.embedding_dim, args.embedding_dim,
        requires_grad=True,
    )
    out = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_fast_parameters": int(Ffast.numel()),
    }
    out["static"] = {
        "inrule": eval_pairs(model, Ffast, task.test_inrule_pairs()),
        "exception": eval_pairs(model, Ffast, task.test_exception_pairs()),
    }
    curve = []
    for trial in range(1, args.trials + 1):
        for b in range(s_all.numel()):
            s = s_all[b:b + 1]
            t = t_all[b:b + 1]
            y = y_all[b:b + 1]
            A_eff = model.A.detach() + Ffast
            p = p_from_A(model, A_eff, s, t, top_m=None)
            loss = -torch.log(p[0, int(y[0])] + 1e-8)
            loss.backward()
            weight = 1.0
            if args.surprise:
                weight = float((1.0 - p[0, int(y[0])].detach()).item())
            with torch.no_grad():
                Ffast.mul_(args.decay)
                Ffast.add_(Ffast.grad, alpha=-args.ttt_lr * weight)
                Ffast.grad.zero_()
        curve.append({
            "trial": trial,
            "inrule": eval_pairs(model, Ffast, task.test_inrule_pairs()),
            "exception": eval_pairs(model, Ffast, task.test_exception_pairs()),
        })
    out["learning_curve"] = curve
    out["final"] = {
        "inrule": eval_pairs(model, Ffast, task.test_inrule_pairs()),
        "exception": eval_pairs(model, Ffast, task.test_exception_pairs()),
    }
    return out


def build_parser():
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
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--ttt_lr", type=float, default=0.05)
    p.add_argument("--decay", type=float, default=1.0)
    p.add_argument("--surprise", action="store_true", default=False)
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
