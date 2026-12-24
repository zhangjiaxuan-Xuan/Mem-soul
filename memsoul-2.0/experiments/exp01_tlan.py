"""E1: Level-1 typed local activation experiment (construction A).

Modes:
  fast_only    : r fixed at zero; single activation of h; decay; reactivation.
  local_only   : h off; local delta learning of r on test pairs.
  local_h      : h on; local delta learning of r; reset h on each trial.
  backprop_local: backprop-initialize r on train pairs, then local learning on test.
  static       : backprop-initialize r on train pairs; no local test learning.
  softmax_ft   : backprop-initialize r; global Adam fine-tuning on test pairs.

All modes use fixed concepts/representations and never add new concepts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tlan import TLAN  # noqa: E402
from src.tasks import make_typed_association_task  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_from_p(p: torch.Tensor, target: torch.Tensor) -> dict:
    with torch.no_grad():
        acc = (p.argmax(dim=-1) == target).float().mean().item()
        target_p = p[torch.arange(p.shape[0]), target].mean().item()
        nll = -torch.log(p[torch.arange(p.shape[0]), target] + 1e-8).mean().item()
        entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1).mean().item()
    return {
        "accuracy": float(acc),
        "target_p": float(target_p),
        "nll": float(nll),
        "entropy": float(entropy),
    }


def evaluate(model: TLAN, source, type_idx, target, use_h: bool | None = None, top_m="default") -> dict:
    with torch.no_grad():
        p, gate = model(source, type_idx, use_h=use_h, top_m=top_m)
    m = metrics_from_p(p, target)
    m["active_fraction"] = float((gate > 0.0).float().mean().item())
    return m


def train_r_backprop(
    model: TLAN,
    source: torch.Tensor,
    type_idx: torch.Tensor,
    target: torch.Tensor,
    epochs: int,
    lr: float,
) -> dict:
    """Dense softmax backprop initialization of r on training pairs."""
    model.zero_h()
    optimizer = torch.optim.Adam([model.r], lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        p, _ = model(source, type_idx, use_h=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), target)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        p, _ = model(source, type_idx, use_h=False, top_m=None)
    return {"final_nll": float(F.nll_loss(torch.log(p + 1e-8), target).item())}


def run(args) -> dict:
    set_seed(args.seed)
    task = make_typed_association_task(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        test_frac=args.test_frac,
        seed=args.seed + 12345,
    )
    tr_s, tr_t, tr_y = task.train_pairs()
    te_s, te_t, te_y = task.test_pairs()
    top_m = None if args.top_m <= 0 else int(args.top_m)

    base_cfg = dict(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        theta=args.theta,
        temperature=args.temperature,
        top_m=top_m,
        lambda_h=args.lambda_h,
        eta_r=args.eta_r,
        init=args.init,
        init_std=args.init_std,
    )

    result: dict = {
        "mode": args.mode,
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_train": task.n_train,
        "n_test": task.n_test,
        "task_seed": args.seed + 12345,
    }

    if args.mode == "fast_only":
        model = TLAN(
            **base_cfg,
            use_h=True,
            use_r_learning=False,
            seed=args.seed,
        )
        model.zero_h()
        result["base"] = evaluate(model, te_s, te_t, te_y, use_h=True)
        model.reset_h(te_s, te_t, te_y, 1.0)
        result["activated"] = evaluate(model, te_s, te_t, te_y, use_h=True)
        model.decay_h(args.decay_steps)
        result["decayed"] = evaluate(model, te_s, te_t, te_y, use_h=True)
        model.reset_h(te_s, te_t, te_y, 1.0)
        result["reactivated"] = evaluate(model, te_s, te_t, te_y, use_h=True)
        return result

    if args.mode in {"local_only", "local_h"}:
        use_h = args.mode == "local_h"
        model = TLAN(
            **base_cfg,
            use_h=use_h,
            use_r_learning=True,
            seed=args.seed,
        )
        model.zero_h()
        r_before = model.r.detach().clone()
        result["initial"] = evaluate(model, te_s, te_t, te_y, use_h=use_h)
        curve = []
        for trial in range(1, args.trials + 1):
            if use_h:
                model.decay_h(1)
            model.local_update(te_s, te_t, te_y, use_h=use_h)
            if use_h:
                model.reset_h(te_s, te_t, te_y, 1.0)
            m = evaluate(model, te_s, te_t, te_y, use_h=use_h)
            m["trial"] = trial
            if use_h:
                m["r_only"] = evaluate(model, te_s, te_t, te_y, use_h=False)
            curve.append(m)
        result["learning_curve"] = curve
        result["final"] = evaluate(model, te_s, te_t, te_y, use_h=use_h)
        if use_h:
            result["final_r_only"] = evaluate(model, te_s, te_t, te_y, use_h=False)
        result["r_locality"] = r_locality(model, r_before, task)
        result["ablation"] = path_ablation(model, task, use_h=use_h, seed=args.seed)
        return result

    if args.mode in {"backprop_local", "static", "softmax_ft"}:
        model = TLAN(
            **base_cfg,
            use_h=False,
            use_r_learning=True,
            seed=args.seed,
        )
        result["init_train"] = train_r_backprop(
            model, tr_s, tr_t, tr_y, epochs=args.epochs, lr=args.lr
        )
        result["train_eval"] = evaluate(model, tr_s, tr_t, tr_y, use_h=False)
        model.zero_h()
        result["test_static"] = evaluate(model, te_s, te_t, te_y, use_h=False)

        if args.mode == "static":
            return result

        if args.mode == "backprop_local":
            r_before = model.r.detach().clone()
            curve = []
            for trial in range(1, args.trials + 1):
                model.local_update(te_s, te_t, te_y, use_h=False)
                m = evaluate(model, te_s, te_t, te_y, use_h=False)
                m["trial"] = trial
                curve.append(m)
            result["learning_curve"] = curve
            result["final"] = evaluate(model, te_s, te_t, te_y, use_h=False)
            result["r_locality"] = r_locality(model, r_before, task)
            result["ablation"] = path_ablation(model, task, use_h=False, seed=args.seed)
            return result

        if args.mode == "softmax_ft":
            optimizer = torch.optim.Adam([model.r], lr=args.lr)
            curve = []
            for trial in range(1, args.trials + 1):
                optimizer.zero_grad()
                p, _ = model(te_s, te_t, use_h=False, top_m=None)
                loss = F.nll_loss(torch.log(p + 1e-8), te_y)
                loss.backward()
                optimizer.step()
                m = evaluate(model, te_s, te_t, te_y, use_h=False)
                m["trial"] = trial
                m["train_loss"] = float(loss.item())
                curve.append(m)
            result["learning_curve"] = curve
            result["final"] = evaluate(model, te_s, te_t, te_y, use_h=False)
            return result

    raise ValueError(f"unknown mode: {args.mode}")


def r_locality(model: TLAN, r_before: torch.Tensor, task) -> dict:
    with torch.no_grad():
        diff = (model.r.detach() - r_before).abs()
        test_rows = task.test_mask
        touched = diff[test_rows]
        untouched = diff[~test_rows]
        return {
            "max_abs_change_touched_rows": float(touched.max().item()) if touched.numel() else 0.0,
            "max_abs_change_untouched_rows": float(untouched.max().item()) if untouched.numel() else 0.0,
            "mean_abs_change_touched_rows": float(touched.mean().item()) if touched.numel() else 0.0,
        }


def path_ablation(model: TLAN, task, use_h: bool, seed: int) -> dict:
    te_s, te_t, te_y = task.test_pairs()
    true_pairs = list(zip(te_s.tolist(), te_t.tolist(), te_y.tolist()))
    g = torch.Generator()
    g.manual_seed(seed + 999)
    random_targets = torch.randint(0, task.n_concepts, (len(true_pairs),), generator=g)
    # avoid the true target where possible
    for i in range(len(true_pairs)):
        if int(random_targets[i]) == int(true_pairs[i][2]) and task.n_concepts > 1:
            random_targets[i] = (random_targets[i] + 1) % task.n_concepts
    random_pairs = [(s, t, int(j)) for (s, t, _), j in zip(true_pairs, random_targets.tolist())]

    r_before = model.r.detach().clone()
    h_before = model.h.detach().clone()
    out = {}
    model.ablate_pairs(true_pairs, reset_r=True, reset_h=True)
    out["true_path_ablated"] = evaluate(model, te_s, te_t, te_y, use_h=use_h)
    with torch.no_grad():
        model.r.copy_(r_before)
        model.h.copy_(h_before)
    model.ablate_pairs(random_pairs, reset_r=True, reset_h=True)
    out["random_path_ablated"] = evaluate(model, te_s, te_t, te_y, use_h=use_h)
    with torch.no_grad():
        model.r.copy_(r_before)
        model.h.copy_(h_before)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="local_only",
                   choices=["fast_only", "local_only", "local_h", "backprop_local", "static", "softmax_ft"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=32)
    p.add_argument("--n_types", type=int, default=4)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--top_m", type=int, default=4, help="0 or negative means dense")
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lambda_h", type=float, default=0.9)
    p.add_argument("--eta_r", type=float, default=0.2)
    p.add_argument("--init", default="zeros", choices=["zeros", "normal"])
    p.add_argument("--init_std", type=float, default=0.1)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--decay_steps", type=int, default=10)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.05)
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
