"""E6: fast-trace decay/reset scan (timer vs leaky) for construction B.

Trains B on one-hop cyclic relations.  Tests:
  - exception edges: reset h on exception target edges, then decay 10/50/100,
    then reactivate;
  - multi-hop 2-step composition: reset h on one-hop edges, then decay,
    then reactivate.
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


def metrics(p: torch.Tensor, target: torch.Tensor) -> dict:
    if p.numel() == 0:
        return {"accuracy": None, "target_p": None}
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        tp = p[torch.arange(p.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def eval_pairs(model, pairs, use_h: bool, use_local: bool = False) -> dict:
    s, t, y = pairs
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=use_local, top_m=model.top_m)
    return metrics(p, y)


def train_b(model, task, epochs: int, lr: float) -> None:
    s, t, y = task.train_pairs()
    model.zero_h()
    model.zero_local()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def transition(model, k: int) -> torch.Tensor:
    n = model.n_concepts
    s = torch.arange(n)
    t = torch.full((n,), k, dtype=torch.long)
    with torch.no_grad():
        p, _ = model(s, t, use_h=True, use_local=False, top_m=model.top_m)
    return p.detach().clone()


def compose(P, seq, sources, shifts, n) -> dict:
    dist = torch.zeros(sources.numel(), n)
    dist[torch.arange(sources.numel()), sources] = 1.0
    for k in seq:
        dist = dist @ P[k]
    shift = sum(shifts[k] for k in seq) % n
    target = (sources + shift) % n
    return metrics(dist, target)


def reset_on_hop(model, task, shifts) -> None:
    n = model.n_concepts
    for k in range(model.n_types):
        s = torch.arange(n)
        t = torch.full((n,), k, dtype=torch.long)
        y = (s + (shifts[k] % n)) % n
        model.reset_h(s, t, y, 1.0)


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
        use_h=True,
        use_local_learning=True,
        use_bias=False,
        local_rule="delta",
        trace_mode=args.trace_mode,
        seed=args.seed,
    )
    out = {"seed": args.seed, "config": vars(args).copy()}
    train_b(model, task, epochs=args.epochs, lr=args.lr)
    model.zero_h()
    model.zero_local()
    out["one_hop_test"] = eval_pairs(model, task.test_inrule_pairs(), use_h=False)

    exc = task.test_exception_pairs()
    es, et, ey = exc
    out["exception_base"] = eval_pairs(model, exc, use_h=True)
    model.reset_h(es, et, ey, 1.0)
    out["exception_activated"] = eval_pairs(model, exc, use_h=True)
    for steps in args.decay_steps:
        model.decay_h(steps)
        out[f"exception_decay{steps}"] = eval_pairs(model, exc, use_h=True)
        model.reset_h(es, et, ey, 1.0)
    out["exception_reactivated"] = eval_pairs(model, exc, use_h=True)

    # multi-hop composition, using one-hop h reset
    model.zero_h()
    reset_on_hop(model, task, tuple(args.shifts))
    P = [transition(model, k) for k in range(args.n_types)]
    sources_by_type = {
        k: task.test_mask[:, k].nonzero(as_tuple=False).flatten()
        for k in range(args.n_types)
    }
    same2 = [(k, k) for k in range(args.n_types)]
    mixed2 = [(a, b) for a in range(args.n_types) for b in range(args.n_types) if a != b]

    def avg(seqs, P_use):
        vals = [compose(P_use, seq, sources_by_type[seq[0]], tuple(args.shifts), args.n_concepts) for seq in seqs]
        return {
            "accuracy": float(sum(v["accuracy"] for v in vals) / len(vals)),
            "target_p": float(sum(v["target_p"] for v in vals) / len(vals)),
        }

    out["compose_activated_same2"] = avg(same2, P)
    out["compose_activated_mixed2"] = avg(mixed2, P)
    for steps in args.decay_steps:
        model.decay_h(steps)
        P = [transition(model, k) for k in range(args.n_types)]
        out[f"compose_decay{steps}_same2"] = avg(same2, P)
        out[f"compose_decay{steps}_mixed2"] = avg(mixed2, P)
        reset_on_hop(model, task, tuple(args.shifts))
        P = [transition(model, k) for k in range(args.n_types)]
    out["compose_reactivated_same2"] = avg(same2, P)
    out["compose_reactivated_mixed2"] = avg(mixed2, P)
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
    p.add_argument("--lambda_h", type=float, default=0.9)
    p.add_argument("--trace_mode", default="timer", choices=["timer", "leaky"])
    p.add_argument("--eta_r", type=float, default=0.2)
    p.add_argument("--decay_steps", type=int, nargs="+", default=[10, 50, 100])
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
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
