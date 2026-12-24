"""E25: causal interventions on a single activation entry.

For a test exception edge (s,k1,e), the same local activation entry is read by
the forward gate, written by local learning, and used in a 2-hop path.  We
perform clamp / ablate / perturb interventions and measure first-hop and final
2-hop behavior.

Interventions:
  - baseline (after local learning)
  - ablate local entry to 0
  - clamp local entry high (+5) / low (-5)
  - activate fast trace h on the edge (and decay)
  - perturb learning target to another target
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

from src.tasks import make_circular_embeddings, make_structured_association_task  # noqa: E402
from src.tlan_shared import TypedGatedAttention  # noqa: E402


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_base(model, task, epochs, lr):
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward(); opt.step()


def transition(model, k, use_local, use_h):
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


def eval_query(model, src, k1, k2, target, edge, use_local=True, use_h=False):
    P = [transition(model, k, use_local, use_h) for k in (k1, k2)]
    P_hard = [hard(p) for p in P]
    dist = torch.zeros(1, model.n_concepts); dist[0, src] = 1.0
    dist_soft = dist @ P[0] @ P[1]
    dist_hard = dist @ P_hard[0] @ P_hard[1]
    first = P[0][src].argmax().item()
    return {
        "final_hard_acc": float(dist_hard[0].argmax().item() == target),
        "final_soft_acc": float(dist_soft[0].argmax().item() == target),
        "final_target_p": float(dist_soft[0, target].item()),
        "first_hop_correct": float(first == edge),
        "first_hop_target": first,
    }


def avg(items):
    keys = items[0].keys()
    return {k: float(sum(i[k] for i in items) / len(items)) for k in keys}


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
        use_bias=False, seed=args.seed,
    )
    train_base(model, task, args.epochs, args.lr)

    # build one query per (k1,k2), using unique (src,k1) rows
    g = torch.Generator(); g.manual_seed(args.seed + 4242)
    queries = []
    used = set()
    for k1 in range(args.n_types):
        sources = task.test_mask[:, k1].nonzero(as_tuple=False).flatten().tolist()
        for k2 in range(args.n_types):
            for _try in range(50):
                src = sources[int(torch.randint(0, len(sources), (1,), generator=g).item())]
                if (src, k1) in used:
                    continue
                base = (src + shifts[k1]) % args.n_concepts
                e = int(torch.randint(0, args.n_concepts, (1,), generator=g).item())
                if e == base:
                    continue
                used.add((src, k1))
                target = (e + shifts[k2]) % args.n_concepts
                queries.append((src, k1, k2, target, e))
                break

    names = ["baseline", "ablate_local", "clamp_high", "clamp_low",
             "h_activated", "h_decayed", "perturb_target"]
    results = {name: [] for name in names}
    for src, k1, k2, target, e in queries:
        model.zero_local(); model.zero_h()
        s = torch.tensor([src]); t = torch.tensor([k1]); y = torch.tensor([e])
        for _ in range(args.trials):
            model.local_update(s, t, y)
        results["baseline"].append(eval_query(model, src, k1, k2, target, e, use_local=True))
        saved = model.local[src, k1, e].item()
        model.local[src, k1, e] = 0.0
        results["ablate_local"].append(eval_query(model, src, k1, k2, target, e, use_local=True))
        model.local[src, k1, e] = 5.0
        results["clamp_high"].append(eval_query(model, src, k1, k2, target, e, use_local=True))
        model.local[src, k1, e] = -5.0
        results["clamp_low"].append(eval_query(model, src, k1, k2, target, e, use_local=True))
        model.local[src, k1, e] = saved

        model.zero_h()
        model.reset_h(torch.tensor([src]), torch.tensor([k1]), torch.tensor([e]), 1.0)
        results["h_activated"].append(eval_query(model, src, k1, k2, target, e, use_local=True, use_h=True))
        model.decay_h(args.decay_steps)
        results["h_decayed"].append(eval_query(model, src, k1, k2, target, e, use_local=True, use_h=True))

        # perturb local learning target to another target and relearn
        model.zero_local(); model.zero_h()
        e2 = (e + 1) % args.n_concepts
        if e2 == e:
            e2 = (e2 + 1) % args.n_concepts
        t2 = (e2 + shifts[k2]) % args.n_concepts
        yy = torch.tensor([e2])
        for _ in range(args.trials):
            model.local_update(s, t, yy)
        results["perturb_target"].append(eval_query(model, src, k1, k2, t2, e2, use_local=True))

    out = {"seed": args.seed, "config": vars(args).copy(), "n_queries": len(queries)}
    for name in names:
        out[name] = avg(results[name])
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
