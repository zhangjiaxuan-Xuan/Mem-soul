"""E3: construction B-MH (typed multi-head gated attention) on the structured
Level-1 task.  Compares n_heads=1 (equivalent to B) with n_heads>1.

Modes:
  B_MH_static        : shared multi-head operator only (no local/h)
  B_MH_local         : shared operator + inference local learning
  B_MH_dense_static  : shared operator evaluated with dense softmax
  B_MH_fast          : shared operator + fast trace activation/decay/reset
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
from src.tlan_multihead import TypedMultiHeadGatedAttention  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_from_p(p: torch.Tensor, target: torch.Tensor) -> dict:
    if p.numel() == 0:
        return {"accuracy": None, "target_p": None, "nll": None, "entropy": None}
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        target_p = p[torch.arange(p.shape[0]), target].mean().item()
        nll = -torch.log(p[torch.arange(p.shape[0]), target] + 1e-8).mean().item()
        entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1).mean().item()
    return {"accuracy": float(acc), "target_p": float(target_p), "nll": float(nll), "entropy": float(entropy)}


def eval_mh(model, pairs, use_h=False, use_local=False, top_m="default") -> dict:
    s, t, y = pairs
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=use_local, top_m=top_m)
    return metrics_from_p(p, y)


def eval_all(task, eval_fn) -> dict:
    return {
        "inrule": eval_fn(task.test_inrule_pairs()),
        "exception": eval_fn(task.test_exception_pairs()),
        "all": eval_fn(task.test_pairs()),
    }


def train_shared(model, task, epochs: int, lr: float) -> dict:
    s, t, y = task.train_pairs()
    model.zero_h()
    model.zero_local()
    params = [model.A, model.U, model.bias, model.router]
    opt = torch.optim.Adam(params, lr=lr)
    final_loss = None
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    return {"final_train_nll": final_loss}


def locality_local(model, task, before: torch.Tensor) -> dict:
    diff = (model.local.detach() - before).abs()
    test_rows = task.test_mask
    return {
        "max_abs_change_touched_rows": float(diff[test_rows].max().item()),
        "max_abs_change_untouched_rows": float(diff[~test_rows].max().item()),
    }


def ablation_exception(model, task, seed: int) -> dict:
    s, t, y = task.test_exception_pairs()
    if s.numel() == 0:
        return {}
    pairs = list(zip(s.tolist(), t.tolist(), y.tolist()))
    g = torch.Generator()
    g.manual_seed(seed + 777)
    random_targets = torch.randint(0, task.n_concepts, (len(pairs),), generator=g)
    for i in range(len(pairs)):
        if int(random_targets[i]) == int(pairs[i][2]) and task.n_concepts > 1:
            random_targets[i] = (random_targets[i] + 1) % task.n_concepts
    random_pairs = [(a, b, int(j)) for (a, b, _), j in zip(pairs, random_targets.tolist())]
    local_before = model.local.detach().clone()
    h_before = model.h.detach().clone()
    model.ablate_pairs(pairs, reset_local=True, reset_h=True)
    out = {"true_local_ablated": eval_mh(model, (s, t, y), use_h=False, use_local=True)}
    with torch.no_grad():
        model.local.copy_(local_before)
        model.h.copy_(h_before)
    model.ablate_pairs(random_pairs, reset_local=True, reset_h=True)
    out["random_local_ablated"] = eval_mh(model, (s, t, y), use_h=False, use_local=True)
    with torch.no_grad():
        model.local.copy_(local_before)
        model.h.copy_(h_before)
    return out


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
    result = {
        "mode": args.mode,
        "seed": args.seed,
        "n_heads": args.n_heads,
        "config": vars(args).copy(),
        "n_train": task.n_train,
        "n_test": task.n_test,
        "n_inrule": int(task.test_inrule_mask.sum().item()),
        "n_exception": int(task.test_exception_mask.sum().item()),
        "n_parameters": None,
    }
    model = TypedMultiHeadGatedAttention(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        embeddings=emb,
        n_heads=args.n_heads,
        theta=args.theta,
        temperature=args.temperature,
        top_m=top_m,
        lambda_h=args.lambda_h,
        eta_r=args.eta_r,
        use_h=(args.mode == "B_MH_fast"),
        use_local_learning=True,
        use_bias=args.use_bias,
        tie_types=args.tie_types,
        share_A=args.share_A,
        type_router=args.type_router,
        hard_router=args.hard_router,
        seed=args.seed,
    )
    result["n_parameters"] = sum(p.numel() for p in model.parameters())
    result["train"] = train_shared(model, task, epochs=args.epochs, lr=args.lr)
    model.zero_h()
    model.zero_local()
    result["train_eval"] = eval_mh(model, task.train_pairs(), use_h=False, use_local=False)
    if args.mode == "B_MH_dense_static":
        result["static_dense"] = eval_all(
            task, lambda pairs: eval_mh(model, pairs, use_h=False, use_local=False, top_m=None)
        )
        return result
    if args.mode == "B_MH_fast":
        result["base"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=True, use_local=False))
        s, t, y = task.test_pairs()
        model.reset_h(s, t, y, 1.0)
        result["activated"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=True, use_local=False))
        model.decay_h(args.decay_steps)
        result["decayed"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=True, use_local=False))
        model.reset_h(s, t, y, 1.0)
        result["reactivated"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=True, use_local=False))
        return result
    result["static"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=False, use_local=False))
    if args.mode == "B_MH_static":
        return result
    local_before = model.local.detach().clone()
    curve = []
    for trial in range(1, args.trials + 1):
        s, t, y = task.test_pairs()
        model.local_update(s, t, y)
        m = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=False, use_local=True))
        m["trial"] = trial
        curve.append(m)
    result["final"] = eval_all(task, lambda pairs: eval_mh(model, pairs, use_h=False, use_local=True))
    result["learning_curve"] = curve
    result["locality"] = locality_local(model, task, local_before)
    result["ablation_exception"] = ablation_exception(model, task, args.seed)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="B_MH_local",
                   choices=["B_MH_static", "B_MH_local", "B_MH_dense_static", "B_MH_fast"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_heads", type=int, default=4)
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
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--decay_steps", type=int, default=10)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--use_bias", action="store_true", default=False)
    p.add_argument("--tie_types", action="store_true", default=False)
    p.add_argument("--share_A", action="store_true", default=False)
    p.add_argument("--type_router", action="store_true", default=False)
    p.add_argument("--hard_router", action="store_true", default=False)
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
