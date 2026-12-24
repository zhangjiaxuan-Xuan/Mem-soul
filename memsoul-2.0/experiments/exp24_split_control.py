"""E24: modular/split control for ActivationCore.

Separate readout gates for computation (shared A), memory (local L) and fast
trace (h), plus an input-dependent router over the three modules.  Local
learning updates L using the memory module's own output p_M.  This is a
modularized contrast to the unified gate of E22.

Trainable: per-module gates, router, local eta and h decay.  Shared A frozen.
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
    s_sup = torch.tensor([r[0] for r in support]); t_sup = torch.tensor([r[1] for r in support])
    y_sup = []
    for s, ty in support:
        base_t = (s + shifts[ty]) % n
        e = int(torch.randint(0, n, (1,), generator=g).item())
        while e == base_t:
            e = int(torch.randint(0, n, (1,), generator=g).item())
        y_sup.append(e)
    y_sup = torch.tensor(y_sup, dtype=torch.long)
    s_base = torch.tensor([r[0] for r in base]); t_base = torch.tensor([r[1] for r in base])
    y_base = torch.tensor([(s + shifts[ty]) % n for s, ty in base], dtype=torch.long)
    return s_sup, t_sup, y_sup, s_base, t_base, y_base


def gate_norm(logits, theta, T):
    g = torch.sigmoid((logits - theta[:, None]) / T[:, None])
    return g / (g.sum(dim=-1, keepdim=True) + 1e-8)


def add_rows(tensor, s, t, values, k, n):
    flat = tensor.reshape(-1, n)
    idx = s * k + t
    add = torch.index_add(torch.zeros_like(flat), 0, idx, values)
    return (flat + add).view(n, k, n)


def reset_edges(tensor, s, t, y, k, n, value=1.0):
    flat = tensor.reshape(-1)
    idx = (s * k + t) * n + y
    add = torch.zeros_like(flat)
    add = torch.index_add(add, 0, idx, value - flat[idx])
    return (flat + add).view(n, k, n)


def forward(E, A, s, t, local, h, params):
    theta_c, T_c, theta_m, T_m, theta_h, T_h, W, b = params
    shared = torch.bmm(E[s].unsqueeze(1), A[t]).squeeze(1) @ E.T
    p_c = gate_norm(shared, theta_c[t], T_c[t])
    p_m = gate_norm(local[s, t], theta_m[t], T_m[t])
    p_h = gate_norm(h[s, t], theta_h[t], T_h[t])
    feat = torch.stack([
        local[s, t].max(dim=-1).values,
        h[s, t].max(dim=-1).values,
    ], dim=-1)  # (B,2)
    W_t = W[t]  # (B,3,2)
    logits = torch.einsum("bf,bof->bo", feat, W_t) + b[t]
    r = torch.softmax(logits, dim=-1)
    p = r[:, 0:1] * p_c + r[:, 1:2] * p_m + r[:, 2:3] * p_h
    return p, p_m, r


def episode_forward(E, A, params, sup, base, inner, delay, n, k):
    theta_c, T_c, theta_m, T_m, theta_h, T_h, W, b, eta, lam = params
    s_sup, t_sup, y_sup, s_base, t_base, y_base = sup + base
    local = torch.zeros(n, k, n)
    h = torch.zeros(n, k, n)
    for _ in range(inner):
        p, p_m, r = forward(E, A, s_sup, t_sup, local, h, (theta_c, T_c, theta_m, T_m, theta_h, T_h, W, b))
        delta = F.one_hot(y_sup, num_classes=n).to(p.dtype) - p_m
        local = add_rows(local, s_sup, t_sup, eta[t_sup, None] * delta, k, n)
        h = h * lam.view(1, k, 1)
        h = reset_edges(h, s_sup, t_sup, y_sup, k, n, 1.0)
    if delay > 0:
        h = h * (lam.view(1, k, 1) ** delay)
    p_exc, _, r_exc = forward(E, A, s_sup, t_sup, local, h, (theta_c, T_c, theta_m, T_m, theta_h, T_h, W, b))
    p_base, _, r_base = forward(E, A, s_base, t_base, local, h, (theta_c, T_c, theta_m, T_m, theta_h, T_h, W, b))
    return p_exc, p_base, r_exc, r_base


def eval_params(E, A, params, test_sources, shifts, episodes, delay, n, k, g):
    exc, base, rmem = [], [], []
    for _ in range(episodes):
        sup = sample_episode(test_sources, 16, 16, n, k, shifts, g)
        pe, pb, rexc, _ = episode_forward(E, A, params, sup[:3], sup[3:], 1, delay, n, k)
        exc.append((pe.argmax(-1) == sup[2]).float().mean().item())
        base.append((pb.argmax(-1) == sup[5]).float().mean().item())
        rmem.append(rexc[:, 1].mean().item())
    return float(sum(exc)/len(exc)), float(sum(base)/len(base)), float(sum(rmem)/len(rmem))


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
    A = base_model.A if args.train_A else base_model.A.detach().clone()
    train_sources, test_sources = get_sources(task)
    g = torch.Generator(); g.manual_seed(args.seed + 4242)

    theta_c = torch.nn.Parameter(torch.full((args.n_types,), args.theta))
    log_Tc = torch.nn.Parameter(torch.full((args.n_types,), math.log(args.temperature)))
    theta_m = torch.nn.Parameter(torch.full((args.n_types,), 0.5))
    log_Tm = torch.nn.Parameter(torch.full((args.n_types,), math.log(0.1)))
    theta_h = torch.nn.Parameter(torch.full((args.n_types,), 0.5))
    log_Th = torch.nn.Parameter(torch.full((args.n_types,), math.log(0.1)))
    W = torch.nn.Parameter(torch.zeros(args.n_types, 3, 2))
    b = torch.nn.Parameter(torch.zeros(args.n_types, 3))
    with torch.no_grad():
        b[:, 0] = 2.0  # start with compute-preferred router
    log_eta = torch.nn.Parameter(torch.full((args.n_types,), math.log(0.2)))
    log_lam = torch.nn.Parameter(torch.full((args.n_types,), math.log(0.9)))
    params_opt = [theta_c, log_Tc, theta_m, log_Tm, theta_h, log_Th, W, b, log_eta, log_lam]
    if args.train_A:
        params_opt.append(A)
    opt = torch.optim.Adam(params_opt, lr=args.meta_lr)
    for it in range(args.meta_iters):
        sup = sample_episode(train_sources, args.n_support, args.n_base,
                             args.n_concepts, args.n_types, shifts, g)
        Tc = F.softplus(log_Tc)+1e-4; Tm = F.softplus(log_Tm)+1e-4; Th = F.softplus(log_Th)+1e-4
        eta = F.softplus(log_eta)+1e-4; lam = torch.sigmoid(log_lam)
        pe, pb, rexc, rbase = episode_forward(
            E, A, (theta_c, Tc, theta_m, Tm, theta_h, Th, W, b, eta, lam),
            sup[:3], sup[3:], args.inner_steps, args.train_delay,
            args.n_concepts, args.n_types,
        )
        loss = F.cross_entropy(pe, sup[2]) + F.cross_entropy(pb, sup[5])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            print(f"iter {it} loss {loss.item():.4f}", flush=True)

    Tc = F.softplus(log_Tc)+1e-4; Tm = F.softplus(log_Tm)+1e-4; Th = F.softplus(log_Th)+1e-4
    eta = F.softplus(log_eta)+1e-4; lam = torch.sigmoid(log_lam)
    learned = (theta_c, Tc, theta_m, Tm, theta_h, Th, W, b, eta, lam)
    init = (
        torch.full((args.n_types,), args.theta), torch.full((args.n_types,), args.temperature),
        torch.full((args.n_types,), 0.5), torch.full((args.n_types,), 0.1),
        torch.full((args.n_types,), 0.5), torch.full((args.n_types,), 0.1),
        torch.zeros(args.n_types, 3, 2), torch.zeros(args.n_types, 3),
        torch.full((args.n_types,), 0.2), torch.full((args.n_types,), 0.9),
    )
    init_b = list(init); init_b[7] = init_b[7].clone(); init_b[7][:, 0] = 2.0; init_b = tuple(init_b)
    out = {"seed": args.seed, "config": vars(args).copy()}
    for delay in args.eval_delays:
        g2 = torch.Generator(); g2.manual_seed(args.seed + 10000 + delay)
        e0, b0, r0 = eval_params(E, A_init, init_b, test_sources, shifts, args.eval_episodes,
                                 delay, args.n_concepts, args.n_types, g2)
        g3 = torch.Generator(); g3.manual_seed(args.seed + 10000 + delay)
        e1, b1, r1 = eval_params(E, A, learned, test_sources, shifts, args.eval_episodes,
                                 delay, args.n_concepts, args.n_types, g3)
        out[f"delay{delay}"] = {
            "initial_exception_acc": e0, "initial_base_acc": b0,
            "learned_exception_acc": e1, "learned_base_acc": b1,
            "learned_router_memory": r1,
        }
    trainable = [theta_c, Tc, theta_m, Tm, theta_h, Th, W, b, eta, lam]
    if args.train_A:
        trainable.append(A)
    out["n_trainable"] = sum(p.numel() for p in trainable)
    out["eta"] = eta.detach().tolist()
    out["lambda"] = lam.detach().tolist()
    no_local = list(learned); no_local[8] = torch.zeros_like(eta); no_local = tuple(no_local)
    g4 = torch.Generator(); g4.manual_seed(args.seed + 9999)
    e_nl, b_nl, r_nl = eval_params(
        E, A, no_local, test_sources, shifts, args.eval_episodes,
        args.train_delay, args.n_concepts, args.n_types, g4,
    )
    out["no_local_ablation"] = {"exception_acc": e_nl, "base_acc": b_nl, "router_memory": r_nl}
    no_h = list(learned); no_h[9] = torch.zeros_like(lam); no_h = tuple(no_h)
    g5 = torch.Generator(); g5.manual_seed(args.seed + 9999)
    e_nh, b_nh, r_nh = eval_params(
        E, A, no_h, test_sources, shifts, args.eval_episodes,
        args.train_delay, args.n_concepts, args.n_types, g5,
    )
    out["no_h_ablation"] = {"exception_acc": e_nh, "base_acc": b_nh, "router_memory": r_nh}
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
    p.add_argument("--inner_steps", type=int, default=1)
    p.add_argument("--train_delay", type=int, default=3)
    p.add_argument("--eval_delays", type=int, nargs="+", default=[0, 3, 5, 10])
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
