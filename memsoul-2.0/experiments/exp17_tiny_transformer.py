"""E17: Level-1.5 S3 tiny Transformer/MoT-like gated attention.

Fixed token embeddings (concept, type, readout, positions).  Only attention/
MLP/readout connection parameters are trained.  Compares dense attention,
top-m sparse attention, MoE/MoT MLP routing.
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
from src.tiny_transformer import TinyTransformer  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(logits, y):
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == y).float().mean().item()
        p = torch.softmax(logits, dim=-1)
        tp = p[torch.arange(p.shape[0]), y].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def run(args):
    set_seed(args.seed)
    shifts = tuple(2 * k + 1 for k in range(args.n_types))
    task = make_structured_association_task(
        n_concepts=args.n_concepts, n_types=args.n_types,
        test_frac=args.test_frac, exception_frac=0.0,
        seed=args.seed + 2024, shifts=shifts,
    )
    emb = make_circular_embeddings(args.n_concepts, dim=args.embedding_dim)
    model = TinyTransformer(
        n_concepts=args.n_concepts, n_types=args.n_types, embeddings=emb,
        n_heads=args.n_heads, mlp_dim=args.mlp_dim, n_layers=args.n_layers,
        top_m=(args.top_m if args.top_m > 0 else None),
        n_experts=args.n_experts, top_k=args.top_k,
        seed=args.seed,
    )
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([p for p in model.parameters()], lr=args.lr)
    final = None
    for _ in range(args.epochs):
        opt.zero_grad()
        logits = model(s, t)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final = float(loss.item())
    ts, tt, ty = task.test_inrule_pairs()
    out = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "train_nll": final,
        "train_eval": metrics(model(s, t), y),
        "test": metrics(model(ts, tt), ty),
    }
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=128)
    p.add_argument("--n_types", type=int, default=16)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=1)
    p.add_argument("--mlp_dim", type=int, default=64)
    p.add_argument("--top_m", type=int, default=0)
    p.add_argument("--n_experts", type=int, default=0)
    p.add_argument("--top_k", type=int, default=1)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.005)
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
