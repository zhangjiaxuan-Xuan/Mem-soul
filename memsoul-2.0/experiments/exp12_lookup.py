"""E12: explicit external lookup-table baseline.

Not a model: an exact key-value table storing train (source,type)->target.
Test rows absent -> uniform.  Local learning adds test entries.  Used only as
an upper-bound memorization control.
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

from src.tasks import make_structured_association_task  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(p, target):
    if p.numel() == 0:
        return {"accuracy": None, "target_p": None}
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        tp = p[torch.arange(p.shape[0]), target].mean().item()
    return {"accuracy": float(acc), "target_p": float(tp)}


def table_p(table, s, t, n):
    p = table[s, t]  # (B,N)
    sums = p.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(p, 1.0 / float(n))
    return torch.where(sums > 0, p / (sums + 1e-8), uniform)


def run(args):
    set_seed(args.seed)
    task = make_structured_association_task(
        n_concepts=args.n_concepts, n_types=args.n_types,
        test_frac=args.test_frac, exception_frac=args.exception_frac,
        seed=args.seed + 2024, shifts=tuple(args.shifts),
    )
    n = args.n_concepts
    table = torch.zeros(n, args.n_types, n)
    s, t, y = task.train_pairs()
    table[s, t, y] = 1.0

    def eval_pairs(pairs):
        s, t, y = pairs
        return metrics(table_p(table, s, t, n), y)

    out = {"seed": args.seed, "config": vars(args).copy()}
    out["train"] = eval_pairs(task.train_pairs())
    out["static"] = {
        "inrule": eval_pairs(task.test_inrule_pairs()),
        "exception": eval_pairs(task.test_exception_pairs()),
        "all": eval_pairs(task.test_pairs()),
    }
    for _ in range(args.trials):
        s, t, y = task.test_pairs()
        table[s, t, y] = 1.0
    out["final"] = {
        "inrule": eval_pairs(task.test_inrule_pairs()),
        "exception": eval_pairs(task.test_exception_pairs()),
        "all": eval_pairs(task.test_pairs()),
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
