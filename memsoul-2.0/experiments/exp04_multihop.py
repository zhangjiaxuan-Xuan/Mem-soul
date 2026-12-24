"""E4: multi-hop / sequence composition with construction B.

Train B on one-hop cyclic relations, then evaluate zero-shot composition of
the learned typed transition operator over 2-step and 3-step type sequences.
Also report hard top-1 composition and path ablation on the learned soft path.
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


def train_b(model: TypedGatedAttention, task, epochs: int, lr: float) -> None:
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


def transition_matrix(model: TypedGatedAttention, k: int, top_m, use_h: bool = False) -> torch.Tensor:
    n = model.n_concepts
    s = torch.arange(n)
    t = torch.full((n,), k, dtype=torch.long)
    with torch.no_grad():
        p, _ = model(s, t, use_h=use_h, use_local=False, top_m=top_m)
    return p.detach().clone()


def metrics_from_dist(dist: torch.Tensor, target: torch.Tensor) -> dict:
    with torch.no_grad():
        acc = (dist.argmax(dim=-1) == target).float().mean().item()
        tp = dist[torch.arange(dist.shape[0]), target].mean().item()
        nll = -torch.log(dist[torch.arange(dist.shape[0]), target] + 1e-8).mean().item()
    return {"accuracy": float(acc), "target_p": float(tp), "nll": float(nll)}


def compose(P: list[torch.Tensor], seq: tuple[int, ...], sources: torch.Tensor, shifts: tuple[int, ...]) -> dict:
    n = P[0].shape[0]
    dist = torch.zeros(sources.numel(), n)
    dist[torch.arange(sources.numel()), sources] = 1.0
    for k in seq:
        dist = dist @ P[k]
    shift = sum(shifts[k] for k in seq) % n
    target = (sources + shift) % n
    return metrics_from_dist(dist, target)


def hard_from_soft(P: torch.Tensor) -> torch.Tensor:
    n = P.shape[0]
    out = torch.zeros_like(P)
    out[torch.arange(n), P.argmax(dim=1)] = 1.0
    return out


def path_ablation_same2(
    P: list[torch.Tensor],
    task,
    sources_by_type: dict[int, torch.Tensor],
    shifts: tuple[int, ...],
    random_ablation: bool,
    seed: int,
) -> dict:
    """Ablate the first-hop or second-hop edge on 2-step same-type paths."""
    n = P[0].shape[0]
    g = torch.Generator()
    g.manual_seed(seed + 4242)
    results = {"first_hop": [], "second_hop": []}
    for k, sources in sources_by_type.items():
        s = shifts[k] % n
        for i in sources.tolist():
            m = (i + s) % n
            j = (i + 2 * s) % n
            # first hop: P[k] row i; path edge i -> m
            P1 = P[k].clone()
            P2 = P[k].clone()
            if random_ablation:
                choices = [x for x in range(n) if x != m]
                m_ablate = choices[int(torch.randint(0, len(choices), (1,), generator=g).item())]
            else:
                m_ablate = m
            P1[i, m_ablate] = 0.0
            P1[i] = P1[i] / (P1[i].sum() + 1e-8)
            dist = torch.zeros(1, n)
            dist[0, i] = 1.0
            dist = dist @ P1 @ P[k]
            results["first_hop"].append(metrics_from_dist(dist, torch.tensor([j])))
            # second hop: row m in P[k]; path edge m -> j
            P2 = P[k].clone()
            if random_ablation:
                choices = [x for x in range(n) if x != j]
                j_ablate = choices[int(torch.randint(0, len(choices), (1,), generator=g).item())]
            else:
                j_ablate = j
            P2[m, j_ablate] = 0.0
            P2[m] = P2[m] / (P2[m].sum() + 1e-8)
            dist2 = torch.zeros(1, n)
            dist2[0, i] = 1.0
            dist2 = dist2 @ P[k] @ P2
            results["second_hop"].append(metrics_from_dist(dist2, torch.tensor([j])))
    out = {}
    for key, vals in results.items():
        out[key] = {
            "accuracy": float(sum(v["accuracy"] for v in vals) / len(vals)),
            "target_p": float(sum(v["target_p"] for v in vals) / len(vals)),
            "n": len(vals),
        }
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
    model = TypedGatedAttention(
        n_concepts=args.n_concepts,
        n_types=args.n_types,
        embeddings=emb,
        theta=args.theta,
        temperature=args.temperature,
        top_m=None if args.top_m <= 0 else int(args.top_m),
        lambda_h=args.lambda_h,
        eta_r=args.eta_r,
        use_h=True,
        use_local_learning=True,
        use_bias=False,
        seed=args.seed,
    )
    train_b(model, task, epochs=args.epochs, lr=args.lr)
    model.zero_h()
    model.zero_local()

    sources_by_type = {
        k: task.test_mask[:, k].nonzero(as_tuple=False).flatten()
        for k in range(args.n_types)
    }
    P = [transition_matrix(model, k, top_m=None if args.top_m <= 0 else args.top_m) for k in range(args.n_types)]
    P_hard = [hard_from_soft(p) for p in P]

    out: dict = {
        "mode": "multihop",
        "seed": args.seed,
        "config": vars(args).copy(),
        "n_test_sources_per_type": int(sources_by_type[0].numel()),
    }

    # one-hop sanity (test sources of each type)
    one_hop = []
    for k, sources in sources_by_type.items():
        t = (sources + (args.shifts[k] % args.n_concepts)) % args.n_concepts
        p = P[k][sources]
        one_hop.append(metrics_from_dist(p, t))
    out["one_hop_test"] = {
        "accuracy": float(sum(m["accuracy"] for m in one_hop) / len(one_hop)),
        "target_p": float(sum(m["target_p"] for m in one_hop) / len(one_hop)),
    }

    def eval_sequences(seqs, P_use, name):
        vals = []
        for seq in seqs:
            sources = sources_by_type[seq[0]]
            vals.append(compose(P_use, seq, sources, tuple(args.shifts)))
        out[name] = {
            "accuracy": float(sum(v["accuracy"] for v in vals) / len(vals)),
            "target_p": float(sum(v["target_p"] for v in vals) / len(vals)),
            "n_sequences": len(seqs),
        }

    K = args.n_types
    same2 = [(k, k) for k in range(K)]
    mixed2 = [(a, b) for a in range(K) for b in range(K) if a != b]
    same3 = [(k, k, k) for k in range(K)]
    mixed3 = [(a, b, c) for a in range(K) for b in range(K) for c in range(K) if len({a, b, c}) > 1]
    eval_sequences(same2, P, "same2_soft")
    eval_sequences(mixed2, P, "mixed2_soft")
    eval_sequences(same3, P, "same3_soft")
    eval_sequences(mixed3, P, "mixed3_soft")
    eval_sequences(same2, P_hard, "same2_hard")
    eval_sequences(mixed2, P_hard, "mixed2_hard")
    eval_sequences(same3, P_hard, "same3_hard")

    # single-step baseline for the same composed targets
    one_step_base = []
    for seq in same2:
        sources = sources_by_type[seq[0]]
        p = P[seq[0]][sources]
        target = (sources + (2 * args.shifts[seq[0]]) % args.n_concepts) % args.n_concepts
        one_step_base.append(metrics_from_dist(p, target))
    out["same2_one_step_baseline"] = {
        "accuracy": float(sum(v["accuracy"] for v in one_step_base) / len(one_step_base)),
        "target_p": float(sum(v["target_p"] for v in one_step_base) / len(one_step_base)),
    }

    out["path_ablation_true"] = path_ablation_same2(
        P, task, sources_by_type, tuple(args.shifts), random_ablation=False, seed=args.seed
    )
    out["path_ablation_random"] = path_ablation_same2(
        P, task, sources_by_type, tuple(args.shifts), random_ablation=True, seed=args.seed
    )

    # fast trace on one-hop edges, then two-hop composition with/without decay
    model.zero_h()
    n = args.n_concepts
    for k in range(args.n_types):
        src = torch.arange(n)
        typ = torch.full((n,), k, dtype=torch.long)
        tgt = (src + (args.shifts[k] % n)) % n
        model.reset_h(src, typ, tgt, 1.0)
    P_act = [transition_matrix(model, k, top_m=None if args.top_m <= 0 else args.top_m, use_h=True) for k in range(args.n_types)]
    eval_sequences(same2, P_act, "same2_h_activated")
    eval_sequences(mixed2, P_act, "mixed2_h_activated")
    model.decay_h(args.decay_steps)
    P_decay = [transition_matrix(model, k, top_m=None if args.top_m <= 0 else args.top_m, use_h=True) for k in range(args.n_types)]
    eval_sequences(same2, P_decay, "same2_h_decayed")
    eval_sequences(mixed2, P_decay, "mixed2_h_decayed")
    for k in range(args.n_types):
        src = torch.arange(n)
        typ = torch.full((n,), k, dtype=torch.long)
        tgt = (src + (args.shifts[k] % n)) % n
        model.reset_h(src, typ, tgt, 1.0)
    P_react = [transition_matrix(model, k, top_m=None if args.top_m <= 0 else args.top_m, use_h=True) for k in range(args.n_types)]
    eval_sequences(same2, P_react, "same2_h_reactivated")
    eval_sequences(mixed2, P_react, "mixed2_h_reactivated")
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
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lambda_h", type=float, default=0.9)
    p.add_argument("--eta_r", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--decay_steps", type=int, default=50)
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
