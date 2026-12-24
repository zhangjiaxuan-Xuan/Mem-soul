"""E19: joint capability probe for the activation system.

One episode needs: type routing (2-hop type sequence), computation (shared
operator), memory (exceptions), local learning (inference update), and fast
trace (h activation/decay).  B is used as the current manual-role baseline.

Workflow:
  1. train B on one-hop cyclic relations (no exceptions);
  2. evaluate base 2-hop hard/soft accuracy;
  3. inject first-hop and second-hop exceptions at test time;
  4. evaluate exceptions before local learning;
  5. local-learning the exception edges; evaluate again;
  6. fast-trace activation/decay/reactivation; locality audit.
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


def train_shared(model, task, epochs, lr):
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def transition(model, k, use_local=False, use_h=False):
    n = model.n_concepts
    s = torch.arange(n)
    t = torch.full((n,), k, dtype=torch.long)
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=use_local, top_m=model.top_m)
    return p.detach().clone()


def hard(p):
    out = torch.zeros_like(p)
    out[torch.arange(p.shape[0]), p.argmax(dim=1)] = 1.0
    return out


def metrics(dists, targets):
    if not dists:
        return {"accuracy": None, "target_p": None, "n": 0}
    accs, tps = [], []
    for d, t in zip(dists, targets):
        accs.append(float(d.argmax().item() == int(t)))
        tps.append(float(d[int(t)].item()))
    return {
        "accuracy": float(sum(accs) / len(accs)),
        "target_p": float(sum(tps) / len(tps)),
        "n": len(accs),
    }


def eval_queries(model, queries, shifts, use_local=False, use_h=False):
    P = [transition(model, k, use_local=use_local, use_h=use_h) for k in range(model.n_types)]
    P_hard = [hard(p) for p in P]
    soft_d, hard_d, targets = [], [], []
    for src, k1, k2, target in queries:
        ds = torch.zeros(1, model.n_concepts)
        ds[0, src] = 1.0
        ds = ds @ P[k1] @ P[k2]
        dh = torch.zeros(1, model.n_concepts)
        dh[0, src] = 1.0
        dh = dh @ P_hard[k1] @ P_hard[k2]
        soft_d.append(ds[0])
        hard_d.append(dh[0])
        targets.append(target)
    return {"soft": metrics(soft_d, targets), "hard": metrics(hard_d, targets)}


def base_queries(task, shifts):
    qs = []
    for k1 in range(task.n_types):
        for k2 in range(task.n_types):
            s = task.test_mask[:, k1].nonzero(as_tuple=False).flatten()
            for i in s.tolist():
                target = (i + shifts[k1] + shifts[k2]) % task.n_concepts
                qs.append((i, k1, k2, target))
    return qs


def make_exception_queries(task, shifts, n_per_type, g):
    n = task.n_concepts
    qs = []
    used = set()
    # first-hop exceptions
    for k1 in range(task.n_types):
        test_sources = task.test_mask[:, k1].nonzero(as_tuple=False).flatten().tolist()
        for _ in range(n_per_type):
            for _try in range(100):
                i = int(torch.randint(0, len(test_sources), (1,), generator=g).item())
                src = test_sources[i]
                k2 = int(torch.randint(0, task.n_types, (1,), generator=g).item())
                base = (src + shifts[k1]) % n
                e = int(torch.randint(0, n, (1,), generator=g).item())
                if e == base:
                    continue
                row = (src, k1)
                if row in used:
                    continue
                used.add(row)
                edge = (src, k1, e)
                qs.append((src, k1, k2, (e + shifts[k2]) % n, edge, "first"))
                break
    # second-hop exceptions
    for k2 in range(task.n_types):
        for _ in range(n_per_type):
            for _try in range(100):
                k1 = int(torch.randint(0, task.n_types, (1,), generator=g).item())
                test_sources = task.test_mask[:, k1].nonzero(as_tuple=False).flatten().tolist()
                i = int(torch.randint(0, len(test_sources), (1,), generator=g).item())
                src = test_sources[i]
                m0 = (src + shifts[k1]) % n
                e = int(torch.randint(0, n, (1,), generator=g).item())
                if e == m0:
                    continue
                row = (m0, k2)
                if row in used:
                    continue
                used.add(row)
                edge = (m0, k2, e)
                qs.append((src, k1, k2, e, edge, "second"))
                break
    return qs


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
        top_m=args.top_m, use_h=True, use_local_learning=True,
        use_bias=False, local_rule="delta", trace_mode="timer", seed=args.seed,
    )
    train_shared(model, task, args.epochs, args.lr)
    model.zero_h(); model.zero_local()
    out = {"seed": args.seed, "config": vars(args).copy()}

    bqs = base_queries(task, shifts)
    out["base_2hop"] = eval_queries(model, [(a, b, c, d) for a, b, c, d in bqs], shifts)

    g = torch.Generator(); g.manual_seed(args.seed + 777)
    eqs = make_exception_queries(task, shifts, args.exceptions_per_type, g)
    # Global exception map: if a path crosses another exception row, its expected
    # target follows that exception too.  This makes the batch probe consistent.
    exc_map = {}
    for q in eqs:
        e = q[4]
        exc_map[(e[0], e[1])] = e[2]

    def global_target(src, k1, k2):
        m = exc_map.get((src, k1), (src + shifts[k1]) % args.n_concepts)
        return exc_map.get((m, k2), (m + shifts[k2]) % args.n_concepts)

    eq_simple = [(q[0], q[1], q[2], global_target(q[0], q[1], q[2])) for q in eqs]
    out["exception_before"] = eval_queries(model, eq_simple, shifts)
    out["n_exception_queries"] = len(eqs)

    # unique exception edges / rows
    edges = []
    for q in eqs:
        edges.append(q[4])
    seen = set()
    uniq = []
    for e in edges:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    used_rows = {(e[0], e[1]) for e in uniq}

    # isolated single-exception capability: no cross-query interference
    iso_values = []
    for q in eqs:
        model.zero_local(); model.zero_h()
        e = q[4]
        edge_s = torch.tensor([e[0]])
        edge_t = torch.tensor([e[1]])
        edge_y = torch.tensor([e[2]])
        for _ in range(args.trials):
            model.local_update(edge_s, edge_t, edge_y)
        iso_values.append(eval_queries(model, [(q[0], q[1], q[2], q[3])], shifts, use_local=True))
    model.zero_local(); model.zero_h()
    out["exception_isolated_after_local"] = {
        "soft": {
            "accuracy": float(sum(v["soft"]["accuracy"] for v in iso_values) / len(iso_values)),
            "target_p": float(sum(v["soft"]["target_p"] for v in iso_values) / len(iso_values)),
            "n": len(iso_values),
        },
        "hard": {
            "accuracy": float(sum(v["hard"]["accuracy"] for v in iso_values) / len(iso_values)),
            "target_p": float(sum(v["hard"]["target_p"] for v in iso_values) / len(iso_values)),
            "n": len(iso_values),
        },
    }

    # fast trace before slow local learning
    model.zero_h()
    for e in uniq:
        model.reset_h(torch.tensor([e[0]]), torch.tensor([e[1]]), torch.tensor([e[2]]), 1.0)
    out["exception_h_before_local_activated"] = eval_queries(
        model, eq_simple, shifts, use_local=False, use_h=True
    )
    model.decay_h(args.decay_steps)
    out["exception_h_before_local_decayed"] = eval_queries(
        model, eq_simple, shifts, use_local=False, use_h=True
    )
    for e in uniq:
        model.reset_h(torch.tensor([e[0]]), torch.tensor([e[1]]), torch.tensor([e[2]]), 1.0)
    out["exception_h_before_local_reactivated"] = eval_queries(
        model, eq_simple, shifts, use_local=False, use_h=True
    )
    model.zero_h()

    # local learning on exception edges only (unique rows)
    s_arr = torch.tensor([e[0] for e in uniq], dtype=torch.long)
    t_arr = torch.tensor([e[1] for e in uniq], dtype=torch.long)
    y_arr = torch.tensor([e[2] for e in uniq], dtype=torch.long)
    local_before = model.local.detach().clone()
    for _ in range(args.trials):
        model.local_update(s_arr, t_arr, y_arr)
    out["exception_after_local"] = eval_queries(model, eq_simple, shifts, use_local=True)
    for kind in ["first", "second"]:
        subset = [(q[0], q[1], q[2], global_target(q[0], q[1], q[2])) for q in eqs if q[5] == kind]
        out[f"exception_after_local_{kind}"] = eval_queries(model, subset, shifts, use_local=True)
    out["base_2hop_after_local"] = eval_queries(
        model, [(a, b, c, d) for a, b, c, d in bqs], shifts, use_local=True
    )
    # base queries whose two-hop path does not touch any exception row
    untouched_base = []
    for src, k1, k2, target in bqs:
        m0 = (src + shifts[k1]) % args.n_concepts
        if (src, k1) in used_rows or (m0, k2) in used_rows:
            continue
        untouched_base.append((src, k1, k2, target))
    out["base_2hop_untouched_after_local"] = eval_queries(
        model, untouched_base, shifts, use_local=True
    )
    diff = (model.local.detach() - local_before).abs()
    touched_rows = torch.zeros(model.local.shape[:2], dtype=torch.bool)
    for e in uniq:
        touched_rows[e[0], e[1]] = True
    out["locality"] = {
        "max_change_touched_rows": float(diff[touched_rows].max().item()) if touched_rows.any() else 0.0,
        "max_change_untouched_rows": float(diff[~touched_rows].max().item()),
    }

    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_concepts", type=int, default=32)
    p.add_argument("--n_types", type=int, default=4)
    p.add_argument("--embedding_dim", type=int, default=8)
    p.add_argument("--test_frac", type=float, default=0.3)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--exceptions_per_type", type=int, default=2)
    p.add_argument("--decay_steps", type=int, default=50)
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
