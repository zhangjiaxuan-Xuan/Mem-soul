"""E16: Level-1.5 S2 multi-hop and sequence-length scale-up.

Train B on one-hop relations at N=128, K=16, d=32.  Then compose the learned
typed transition operator over sequence lengths L=1,2,4,8,16, both soft (top-4)
and hard (top-1) transitions.  Also test timer fast-trace activation/decay on
L=2/4 sequences.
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


def metrics(dist, target):
    if dist.numel() == 0:
        return {"accuracy": None, "target_p": None}
    with torch.no_grad():
        acc = (dist.argmax(dim=-1) == target).float().mean().item()
        tp = dist[torch.arange(dist.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def train_shared(model, task, epochs, lr):
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def transition(model, k, use_h=False):
    n = model.n_concepts
    s = torch.arange(n)
    t = torch.full((n,), k, dtype=torch.long)
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=False, top_m=model.top_m)
    return p.detach().clone()


def hard(p):
    out = torch.zeros_like(p)
    out[torch.arange(p.shape[0]), p.argmax(dim=1)] = 1.0
    return out


def compose(P, seq, sources, shifts, n):
    dist = torch.zeros(sources.numel(), n)
    dist[torch.arange(sources.numel()), sources] = 1.0
    for k in seq:
        dist = dist @ P[k]
    shift = sum(shifts[k] for k in seq) % n
    target = (sources + shift) % n
    return metrics(dist, target)


def avg_sequences(P, seqs, sources_by_type, shifts, n):
    vals = [compose(P, seq, sources_by_type[seq[0]], shifts, n) for seq in seqs]
    return {
        "accuracy": float(sum(v["accuracy"] for v in vals) / len(vals)),
        "target_p": float(sum(v["target_p"] for v in vals) / len(vals)),
        "n_sequences": len(seqs),
    }


def run(args):
    set_seed(args.seed)
    shifts = tuple(2 * k + 1 for k in range(args.n_types))
    task = make_structured_association_task(
        n_concepts=args.n_concepts, n_types=args.n_types,
        test_frac=args.test_frac, exception_frac=0.0,
        seed=args.seed + 2024, shifts=shifts,
    )
    emb = make_circular_embeddings(args.n_concepts, dim=args.embedding_dim)
    model = TypedGatedAttention(
        n_concepts=args.n_concepts, n_types=args.n_types, embeddings=emb,
        theta=args.theta, temperature=args.temperature,
        top_m=args.top_m, use_h=True, use_local_learning=False,
        use_bias=False, local_rule="delta", trace_mode="timer", seed=args.seed,
    )
    train_shared(model, task, args.epochs, args.lr)
    model.zero_h(); model.zero_local()
    out = {"seed": args.seed, "config": vars(args).copy()}
    P_soft = [transition(model, k) for k in range(args.n_types)]
    P_hard = [hard(p) for p in P_soft]
    sources_by_type = {
        k: task.test_mask[:, k].nonzero(as_tuple=False).flatten()
        for k in range(args.n_types)
    }

    lengths = args.lengths
    for L in lengths:
        same = [(k,) * L for k in range(args.n_types)]
        g = torch.Generator()
        g.manual_seed(args.seed + 1000 + L)
        mixed = [
            tuple(int(x) for x in torch.randint(0, args.n_types, (L,), generator=g))
            for _ in range(args.n_mixed)
        ]
        out[f"L{L}_soft_same"] = avg_sequences(P_soft, same, sources_by_type, shifts, args.n_concepts)
        out[f"L{L}_soft_mixed"] = avg_sequences(P_soft, mixed, sources_by_type, shifts, args.n_concepts)
        out[f"L{L}_hard_same"] = avg_sequences(P_hard, same, sources_by_type, shifts, args.n_concepts)
        out[f"L{L}_hard_mixed"] = avg_sequences(P_hard, mixed, sources_by_type, shifts, args.n_concepts)

    # fast trace on one-hop edges, evaluate L=2/4
    for k in range(args.n_types):
        s = torch.arange(args.n_concepts)
        t = torch.full((args.n_concepts,), k, dtype=torch.long)
        y = (s + shifts[k]) % args.n_concepts
        model.reset_h(s, t, y, 1.0)
    P_act = [transition(model, k, use_h=True) for k in range(args.n_types)]
    for L in [2, 4]:
        same = [(k,) * L for k in range(args.n_types)]
        g = torch.Generator(); g.manual_seed(args.seed + 2000 + L)
        mixed = [tuple(int(x) for x in torch.randint(0, args.n_types, (L,), generator=g)) for _ in range(args.n_mixed)]
        out[f"L{L}_h_activated_same"] = avg_sequences(P_act, same, sources_by_type, shifts, args.n_concepts)
        out[f"L{L}_h_activated_mixed"] = avg_sequences(P_act, mixed, sources_by_type, shifts, args.n_concepts)
    model.decay_h(args.decay_steps)
    P_decay = [transition(model, k, use_h=True) for k in range(args.n_types)]
    for L in [2, 4]:
        same = [(k,) * L for k in range(args.n_types)]
        g = torch.Generator(); g.manual_seed(args.seed + 3000 + L)
        mixed = [tuple(int(x) for x in torch.randint(0, args.n_types, (L,), generator=g)) for _ in range(args.n_mixed)]
        out[f"L{L}_h_decayed_same"] = avg_sequences(P_decay, same, sources_by_type, shifts, args.n_concepts)
        out[f"L{L}_h_decayed_mixed"] = avg_sequences(P_decay, mixed, sources_by_type, shifts, args.n_concepts)
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=128)
    p.add_argument("--n_types", type=int, default=16)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--n_mixed", type=int, default=64)
    p.add_argument("--decay_steps", type=int, default=50)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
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
