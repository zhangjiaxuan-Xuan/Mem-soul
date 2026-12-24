"""E27: causal intervention on the shared operator A.

Same query structure as before: first-hop k1 then k2.  We perturb the shared
operator A_{k1} to redirect the first hop to e, ablate A_{k1}, or clamp/scale it.
Measure first-hop and final 2-hop behavior.  This complements E25 (local entry)
and E23 (fast trace) as the shared-operator causal arm.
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


def transition(model, k):
    n = model.n_concepts
    # Raw shared-operator argmax; this isolates A from gate saturation.
    with torch.no_grad():
        scores = model.E @ model.A[k] @ model.E.T
        out = torch.zeros_like(scores)
        out[torch.arange(n), scores.argmax(dim=1)] = 1.0
    return out


def hard(p):
    out = torch.zeros_like(p)
    out[torch.arange(p.shape[0]), p.argmax(dim=1)] = 1.0
    return out


def eval_2hop(model, src, k1, k2, target, first_target):
    P = [transition(model, k) for k in (k1, k2)]
    P_hard = [hard(p) for p in P]
    d = torch.zeros(1, model.n_concepts); d[0, src] = 1.0
    dist_h = (d @ P_hard[0] @ P_hard[1])[0]
    dist_s = (d @ P[0] @ P[1])[0]
    return {
        "final_hard_acc": float(dist_h.argmax().item() == target),
        "final_target_p": float(dist_s[target].item()),
        "first_hop_correct": float(P_hard[0][src].argmax().item() == first_target),
    }


def avg(items):
    return {k: float(sum(i[k] for i in items) / len(items)) for k in items[0]}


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
        top_m=args.top_m, use_h=False, use_local_learning=False,
        use_bias=False, seed=args.seed,
    )
    train_base(model, task, args.epochs, args.lr)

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
                used.add((src, k1))
                base_first = (src + shifts[k1]) % args.n_concepts
                base_final = (base_first + shifts[k2]) % args.n_concepts
                e = (base_first + args.redirect) % args.n_concepts
                final_e = (e + shifts[k2]) % args.n_concepts
                queries.append((src, k1, k2, base_final, base_first, e, final_e))
                break

    results = {name: [] for name in
               ["baseline", "redirect_A", "ablate_A", "clamp_A_high", "clamp_A_low"]}
    for src, k1, k2, base_final, base_first, e, final_e in queries:
        results["baseline"].append(eval_2hop(model, src, k1, k2, base_final, base_first))
        A0 = model.A[k1].detach().clone()
        # redirect: rank-one boost E[src] E[e]^T on A_k1
        with torch.no_grad():
            # Boost target e with a rank-one term on A_{k1}.
            model.A[k1].add_(args.alpha * torch.outer(model.E[src], model.E[e]))
        results["redirect_A"].append(eval_2hop(model, src, k1, k2, final_e, e))
        with torch.no_grad():
            model.A[k1].copy_(torch.zeros_like(A0))
        results["ablate_A"].append(eval_2hop(model, src, k1, k2, base_final, base_first))
        with torch.no_grad():
            model.A[k1].copy_(A0 * 5.0)
        results["clamp_A_high"].append(eval_2hop(model, src, k1, k2, base_final, base_first))
        with torch.no_grad():
            model.A[k1].copy_(A0 * 0.2)
        results["clamp_A_low"].append(eval_2hop(model, src, k1, k2, base_final, base_first))
        with torch.no_grad():
            model.A[k1].copy_(A0)

    out = {"seed": args.seed, "config": vars(args).copy(), "n_queries": len(queries)}
    for name in results:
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
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--redirect", type=int, default=5)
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
