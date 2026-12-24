"""E23: fast-only capability probe -- train and test fast trace without local
learning.

Support exceptions are presented but local learning is disabled (eta=0).  The
fast trace h is reset on support edges, decays for D steps, and must carry the
new exception to a query.  The shared A is frozen from base training; gate
theta/T, shared/h mixing and decay lambda are trainable.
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

from src.tasks import make_circular_embeddings, make_structured_association_task  # noqa: E402
from src.tlan_shared import TypedGatedAttention  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_base(model, task, epochs, lr):
    s, t, y = task.train_pairs()
    opt = torch.optim.Adam([model.A, model.bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = model(s, t, use_h=False, use_local=False, top_m=None)
        loss = F.nll_loss(torch.log(p + 1e-8), y)
        loss.backward()
        opt.step()


def get_sources(task):
    train, test = {}, {}
    for k in range(task.n_types):
        train[k] = task.train_mask[:, k].nonzero(as_tuple=False).flatten().tolist()
        test[k] = task.test_mask[:, k].nonzero(as_tuple=False).flatten().tolist()
    return train, test


def sample_episode(sources_by_type, n_support, n_base, n, k, shifts, g):
    rows, seen = [], set()
    while len(rows) < n_support + n_base:
        ty = int(torch.randint(0, k, (1,), generator=g).item())
        s = sources_by_type[ty][int(torch.randint(0, len(sources_by_type[ty]), (1,), generator=g).item())]
        if (s, ty) in seen:
            continue
        seen.add((s, ty)); rows.append((s, ty))
    support, base = rows[:n_support], rows[n_support:]
    s_sup = torch.tensor([r[0] for r in support])
    t_sup = torch.tensor([r[1] for r in support])
    y_sup = []
    for s, ty in support:
        base_t = (s + shifts[ty]) % n
        e = int(torch.randint(0, n, (1,), generator=g).item())
        while e == base_t:
            e = int(torch.randint(0, n, (1,), generator=g).item())
        y_sup.append(e)
    y_sup = torch.tensor(y_sup, dtype=torch.long)
    s_base = torch.tensor([r[0] for r in base])
    t_base = torch.tensor([r[1] for r in base])
    y_base = torch.tensor([(s + shifts[ty]) % n for s, ty in base], dtype=torch.long)
    return s_sup, t_sup, y_sup, s_base, t_base, y_base


def forward(E, A, s, t, h, theta, T, mix_shared, mix_h):
    q = torch.bmm(E[s].unsqueeze(1), A[t]).squeeze(1)
    shared = q @ E.T
    logits = mix_shared[t, None] * shared + mix_h[t, None] * h[s, t]
    gate = torch.sigmoid((logits - theta[t, None]) / T[t, None])
    return gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)


def reset_rows(tensor, s, t, k, n, value=1.0):
    flat = tensor.view(-1, n)
    idx = s * k + t
    rows = tensor[s, t]
    add = torch.ones_like(rows) * value - rows
    upd = torch.index_add(torch.zeros_like(flat), 0, idx, add)
    return (flat + upd).view(n, k, n)


def episode_forward(E, A, params, sup, base, delay, n, k):
    theta, T, mix_shared, mix_h, lam = params
    s_sup, t_sup, y_sup, s_base, t_base, y_base = sup + base
    h = torch.zeros(n, k, n)
    h = reset_rows(h, s_sup, t_sup, k, n, 1.0)
    if delay > 0:
        h = h * (lam.view(1, k, 1) ** delay)
    p_exc = forward(E, A, s_sup, t_sup, h, theta, T, mix_shared, mix_h)
    p_base = forward(E, A, s_base, t_base, h, theta, T, mix_shared, mix_h)
    return p_exc, p_base


def eval_params(E, A, params, test_sources, shifts, episodes, delay, n, k, g):
    exc_acc, base_acc = [], []
    for _ in range(episodes):
        sup = sample_episode(test_sources, 16, 16, n, k, shifts, g)
        p_exc, p_base = episode_forward(E, A, params, sup[:3], sup[3:], delay, n, k)
        exc_acc.append((p_exc.argmax(-1) == sup[2]).float().mean().item())
        base_acc.append((p_base.argmax(-1) == sup[5]).float().mean().item())
    return float(sum(exc_acc) / len(exc_acc)), float(sum(base_acc) / len(base_acc))


def run(args):
    set_seed(args.seed)
    shifts = tuple(2 * k + 1 for k in range(args.n_types))
    task = make_structured_association_task(
        n_concepts=args.n_concepts, n_types=args.n_types,
        test_frac=args.test_frac, exception_frac=0.0,
        seed=args.seed + 2024, shifts=shifts,
    )
    emb = make_circular_embeddings(args.n_concepts, dim=args.embedding_dim)
    base_model = TypedGatedAttention(
        n_concepts=args.n_concepts, n_types=args.n_types, embeddings=emb,
        theta=args.theta, temperature=args.temperature,
        top_m=args.top_m, use_h=False, use_local_learning=True,
        use_bias=False, seed=args.seed,
    )
    train_base(base_model, task, args.epochs, args.lr)
    E = base_model.E.detach().clone()
    A = base_model.A.detach().clone()
    train_sources, test_sources = get_sources(task)
    g = torch.Generator(); g.manual_seed(args.seed + 4242)

    theta = torch.nn.Parameter(torch.full((args.n_types,), args.theta))
    log_T = torch.nn.Parameter(torch.full((args.n_types,), math.log(args.temperature)))
    log_shared = torch.nn.Parameter(torch.full((args.n_types,), math.log(1.0)))
    log_h = torch.nn.Parameter(torch.full((args.n_types,), math.log(1.0)))
    log_lam = torch.nn.Parameter(torch.full((args.n_types,), math.log(0.9)))
    opt = torch.optim.Adam([theta, log_T, log_shared, log_h, log_lam], lr=args.meta_lr)
    for it in range(args.meta_iters):
        sup = sample_episode(train_sources, args.n_support, args.n_base,
                             args.n_concepts, args.n_types, shifts, g)
        T = F.softplus(log_T) + 1e-4
        mix_shared = F.softplus(log_shared)
        mix_h = F.softplus(log_h)
        lam = torch.sigmoid(log_lam)
        p_exc, p_base = episode_forward(
            E, A, (theta, T, mix_shared, mix_h, lam),
            sup[:3], sup[3:], args.train_delay, args.n_concepts, args.n_types,
        )
        loss = F.cross_entropy(p_exc, sup[2]) + F.cross_entropy(p_base, sup[5])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            print(f"iter {it} loss {loss.item():.4f}", flush=True)

    T = F.softplus(log_T) + 1e-4
    mix_shared = F.softplus(log_shared)
    mix_h = F.softplus(log_h)
    lam = torch.sigmoid(log_lam)
    learned = (theta, T, mix_shared, mix_h, lam)
    init = (
        torch.full((args.n_types,), args.theta),
        torch.full((args.n_types,), args.temperature),
        torch.ones(args.n_types), torch.ones(args.n_types),
        torch.full((args.n_types,), 0.9),
    )
    out = {"seed": args.seed, "config": vars(args).copy()}
    for delay in args.eval_delays:
        g2 = torch.Generator(); g2.manual_seed(args.seed + 10000 + delay)
        e0, b0 = eval_params(E, A, init, test_sources, shifts, args.eval_episodes,
                             delay, args.n_concepts, args.n_types, g2)
        g3 = torch.Generator(); g3.manual_seed(args.seed + 10000 + delay)
        e1, b1 = eval_params(E, A, learned, test_sources, shifts, args.eval_episodes,
                             delay, args.n_concepts, args.n_types, g3)
        out[f"delay{delay}"] = {
            "initial_exception_acc": e0, "initial_base_acc": b0,
            "learned_exception_acc": e1, "learned_base_acc": b1,
        }
    # learned with h disabled
    no_h = (theta, T, mix_shared, torch.zeros_like(mix_h), lam)
    g4 = torch.Generator(); g4.manual_seed(args.seed + 9999)
    e_no_h, _ = eval_params(E, A, no_h, test_sources, shifts, args.eval_episodes,
                            args.train_delay, args.n_concepts, args.n_types, g4)
    out["no_h_ablation"] = {"exception_acc": e_no_h}
    manual_high_h = (
        torch.full((args.n_types,), args.theta),
        torch.full((args.n_types,), args.temperature),
        torch.ones(args.n_types),
        torch.full((args.n_types,), 10.0),
        torch.ones(args.n_types),
    )
    g5 = torch.Generator(); g5.manual_seed(args.seed + 9999)
    e_high_h, _ = eval_params(E, A, manual_high_h, test_sources, shifts, args.eval_episodes,
                              args.train_delay, args.n_concepts, args.n_types, g5)
    out["manual_high_h"] = {"exception_acc": e_high_h}
    out.update({
        "theta": theta.detach().tolist(), "T": T.detach().tolist(),
        "mix_shared": mix_shared.detach().tolist(), "mix_h": mix_h.detach().tolist(),
        "lambda": lam.detach().tolist(),
    })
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
    p.add_argument("--meta_iters", type=int, default=300)
    p.add_argument("--meta_lr", type=float, default=0.01)
    p.add_argument("--train_delay", type=int, default=3)
    p.add_argument("--eval_delays", type=int, nargs="+", default=[0, 1, 3, 5, 10])
    p.add_argument("--n_support", type=int, default=16)
    p.add_argument("--n_base", type=int, default=16)
    p.add_argument("--eval_episodes", type=int, default=20)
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
