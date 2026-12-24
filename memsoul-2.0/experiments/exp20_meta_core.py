"""E20: ActivationCore v0 -- train internal dynamics, not hand-assigned roles.

A frozen shared A (from B) and trainable readout/update dynamics:
  - per-type gate threshold theta
  - per-type gate temperature T
  - per-type local update rate eta
  - per-type mixing weights for shared vs local state

Meta-training episodes: support exceptions are injected and local updates are
unrolled (differentiable) for several steps; query exceptions and untouched
base rows are evaluated.  This tests whether internal degrees (eta/gate/mix)
can be learned instead of set by hand.

Fast trace h is intentionally not trained in v0; it is the next loop.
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
    out = {}
    for k in range(task.n_types):
        out[k] = task.train_mask[:, k].nonzero(as_tuple=False).flatten().tolist()
    test = {}
    for k in range(task.n_types):
        test[k] = task.test_mask[:, k].nonzero(as_tuple=False).flatten().tolist()
    return out, test


def sample_episode(sources_by_type, n_support, n_base, n, k, shifts, g):
    rows = []
    seen = set()
    while len(rows) < n_support + n_base:
        ty = int(torch.randint(0, k, (1,), generator=g).item())
        choices = sources_by_type[ty]
        if not choices:
            continue
        s = choices[int(torch.randint(0, len(choices), (1,), generator=g).item())]
        if (s, ty) in seen:
            continue
        seen.add((s, ty))
        rows.append((s, ty))
    support = rows[:n_support]
    base = rows[n_support:]
    s_sup = torch.tensor([r[0] for r in support], dtype=torch.long)
    t_sup = torch.tensor([r[1] for r in support], dtype=torch.long)
    y_sup = []
    for s, ty in support:
        base_t = (s + shifts[ty]) % n
        e = int(torch.randint(0, n, (1,), generator=g).item())
        while e == base_t:
            e = int(torch.randint(0, n, (1,), generator=g).item())
        y_sup.append(e)
    y_sup = torch.tensor(y_sup, dtype=torch.long)
    s_base = torch.tensor([r[0] for r in base], dtype=torch.long)
    t_base = torch.tensor([r[1] for r in base], dtype=torch.long)
    y_base = torch.tensor([(s + shifts[ty]) % n for s, ty in base], dtype=torch.long)
    return s_sup, t_sup, y_sup, s_base, t_base, y_base


def forward_dense(E, A, s, t, local, theta, T, mix_shared, mix_local):
    E_s = E[s]
    A_t = A[t]
    q = torch.bmm(E_s.unsqueeze(1), A_t).squeeze(1)
    shared = q @ E.T
    local_term = local[s, t]
    logits = mix_shared[t, None] * shared + mix_local[t, None] * local_term
    gate = torch.sigmoid((logits - theta[t, None]) / T[t, None])
    return gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)


def local_update(local, s, t, y, p, eta, n, k):
    y_onehot = F.one_hot(y, num_classes=n).to(p.dtype)
    delta = y_onehot - p
    flat = local.view(-1, n)
    idx = s * k + t
    add = torch.index_add(
        torch.zeros_like(flat), 0, idx, eta[t, None] * delta
    )
    return (flat + add).view(n, k, n)


def run_episode(E, A, params, support, base, inner, top_m, n, k):
    theta, T, eta, mix_shared, mix_local = params
    s_sup, t_sup, y_sup, s_base, t_base, y_base = support + base
    local = torch.zeros(n, k, n)
    for _ in range(inner):
        p = forward_dense(E, A, s_sup, t_sup, local, theta, T, mix_shared, mix_local)
        local = local_update(local, s_sup, t_sup, y_sup, p, eta, n, k)
    p_exc = forward_dense(E, A, s_sup, t_sup, local, theta, T, mix_shared, mix_local)
    p_base = forward_dense(E, A, s_base, t_base, local, theta, T, mix_shared, mix_local)
    return p_exc, p_base, local


def eval_params(E, A, params, test_sources, shifts, episodes, inner, n, k, g):
    exc_acc, base_acc = [], []
    for _ in range(episodes):
        support = sample_episode(test_sources, 16, 16, n, k, shifts, g)
        p_exc, p_base, _ = run_episode(E, A, params, support[:3], support[3:], inner, None, n, k)
        exc_acc.append((p_exc.argmax(-1) == support[2]).float().mean().item())
        base_acc.append((p_base.argmax(-1) == support[5]).float().mean().item())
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
    A_init = base_model.A.detach().clone()
    A = base_model.A if args.train_A else base_model.A.detach()
    train_sources, test_sources = get_sources(task)
    g = torch.Generator(); g.manual_seed(args.seed + 4242)

    theta = torch.nn.Parameter(torch.full((args.n_types,), args.theta))
    log_T = torch.nn.Parameter(torch.full((args.n_types,), math.log(args.temperature)))
    log_eta = torch.nn.Parameter(torch.full((args.n_types,), math.log(args.eta)))
    log_shared = torch.nn.Parameter(torch.full((args.n_types,), math.log(1.0)))
    log_local = torch.nn.Parameter(torch.full((args.n_types,), math.log(1.0)))
    params_opt = [theta, log_T, log_eta, log_shared, log_local]
    if args.train_A:
        params_opt.append(A)
    opt = torch.optim.Adam(params_opt, lr=args.meta_lr)

    for it in range(args.meta_iters):
        support = sample_episode(train_sources, args.n_support, args.n_base,
                                 args.n_concepts, args.n_types, shifts, g)
        T = F.softplus(log_T) + 1e-4
        eta = F.softplus(log_eta) + 1e-4
        mix_shared = F.softplus(log_shared)
        mix_local = F.softplus(log_local)
        p_exc, p_base, _ = run_episode(
            E, A, (theta, T, eta, mix_shared, mix_local),
            support[:3], support[3:], args.inner_steps, None, args.n_concepts, args.n_types,
        )
        loss = F.cross_entropy(p_exc, support[2]) + F.cross_entropy(p_base, support[5])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            print(f"iter {it} loss {loss.item():.4f}", flush=True)

    T = F.softplus(log_T) + 1e-4
    eta = F.softplus(log_eta) + 1e-4
    mix_shared = F.softplus(log_shared)
    mix_local = F.softplus(log_local)
    learned = (theta, T, eta, mix_shared, mix_local)
    init = (
        torch.full((args.n_types,), args.theta),
        torch.full((args.n_types,), args.temperature),
        torch.full((args.n_types,), args.eta),
        torch.ones(args.n_types),
        torch.ones(args.n_types),
    )
    g2 = torch.Generator(); g2.manual_seed(args.seed + 9999)
    exc_init, base_init = eval_params(
        E, A_init, init, test_sources, shifts, args.eval_episodes, args.inner_steps,
        args.n_concepts, args.n_types, g2,
    )
    g3 = torch.Generator(); g3.manual_seed(args.seed + 9999)
    exc_learned, base_learned = eval_params(
        E, A, learned, test_sources, shifts, args.eval_episodes, args.inner_steps,
        args.n_concepts, args.n_types, g3,
    )
    out = {
        "seed": args.seed,
        "config": vars(args).copy(),
        "initial": {"exception_acc": exc_init, "base_acc": base_init},
        "learned": {"exception_acc": exc_learned, "base_acc": base_learned},
        "theta": theta.detach().tolist(),
        "T": T.detach().tolist(),
        "eta": eta.detach().tolist(),
        "mix_shared": mix_shared.detach().tolist(),
        "mix_local": mix_local.detach().tolist(),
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
    p.add_argument("--eta", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--meta_iters", type=int, default=300)
    p.add_argument("--meta_lr", type=float, default=0.01)
    p.add_argument("--inner_steps", type=int, default=5)
    p.add_argument("--n_support", type=int, default=16)
    p.add_argument("--n_base", type=int, default=16)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--train_A", action="store_true", default=False)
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
