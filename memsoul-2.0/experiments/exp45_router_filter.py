"""E45: teacher-assisted raw router for the activation-only hidden-context core.

After HMM-EM experts are fitted without labels, we compute a causal HMM filter
posterior f_t = p(mode_t | observations before t) on training sequences and
train the raw-input recurrent router with:
    MSE(prediction) + lambda_aux * CE(gate_t, f_t).
The filter is causal and uses no true mode labels.  At test only the raw
router is used.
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


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)


def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def make_dynamics(seed, k_modes=3):
    g = torch.Generator(); g.manual_seed(seed)
    angles = [0.0, 0.8, -0.9][:k_modes]
    A = [0.9 * rotation(a) for a in angles]
    B = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(k_modes)]
    b = [torch.randn(2, generator=g) * 0.05 for _ in range(k_modes)]
    return A, B, b


def make_data(seed, episodes, horizon, noise, seg=5):
    A, B, b = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, K = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // seg) % 3
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(x_next); ks.append(k)
            x = x_next
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(K)


def fit_ridge(X, Y, ridge):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1], device=X.device), X.T @ Y).T


def weighted_ridge(X, Y, w, ridge):
    Xw = X * w[:, None]
    return torch.linalg.solve(Xw.T @ X + ridge * torch.eye(X.shape[1], device=X.device), Xw.T @ Y).T


def hmm_filter_targets(X, Y, W, gamma, stay=0.8):
    K = len(W); n_ep, T = X.shape[:2]
    device = X.device
    Tmat = torch.full((K, K), (1.0 - stay) / (K - 1), device=device)
    Tmat.fill_diagonal_(stay)
    targets = torch.zeros(n_ep, T, K, device=device)
    for e in range(n_ep):
        f = torch.ones(K, device=device) / K
        for t in range(T):
            targets[e, t] = f
            errs = torch.stack([((Y[e, t] - W[k] @ X[e, t]) ** 2).mean() for k in range(K)])
            post = f * torch.softmax(-gamma * errs, dim=0)
            post = post / (post.sum() + 1e-8)
            f = post @ Tmat
    return targets


def train_router(W, Xtr, Ytr, targets, router, epochs, lr, lambda_aux):
    K = len(W); H = router[0].shape[0]
    opt = torch.optim.Adam(router, lr=lr)
    Wd = [w.detach() for w in W]
    for _ in range(epochs):
        opt.zero_grad(); loss = 0.0; aux = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H)
            for t in range(Xtr.shape[1]):
                h = torch.tanh(Xtr[e, t] @ router[0].T + h @ router[1].T + router[2])
                g = torch.softmax(h @ router[3].T, dim=-1)
                pred = sum(g[k] * (Wd[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
                if lambda_aux > 0:
                    aux = aux - (targets[e, t] * torch.log(g + 1e-8)).sum()
        total = loss / (Xtr.shape[0] * Xtr.shape[1])
        if lambda_aux > 0:
            total = total + lambda_aux * aux / (Xtr.shape[0] * Xtr.shape[1])
        total.backward(); opt.step()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=200.0)
    p.add_argument("--stay", type=float, default=0.8)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--lambda_aux", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--target", choices=["filter", "full", "true"], default="filter")
    args = p.parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, 40, 0.05)
    Xte, Yte, Kte = make_data(args.seed + 22, 40, 40, 0.05)
    Xtr, Ytr, Xte, Yte, Kte = Xtr.to(device), Ytr.to(device), Xte.to(device), Yte.to(device), Kte.to(device)
    K = 3; Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    W = [torch.nn.Parameter(torch.randn(2, 5, device=device) * 0.3) for _ in range(K)]
    # HMM-EM experts (same as E43)
    from itertools import permutations  # noqa: F401
    for _ in range(20):
        with torch.no_grad():
            # full-sequence posteriors, using the same forward-backward as E43
            Tmat = torch.full((K, K), (1.0 - args.stay) / (K - 1), device=device)
            Tmat.fill_diagonal_(args.stay); logT = torch.log(Tmat + 1e-8)
            post = torch.zeros(80, 40, K, device=device)
            for e in range(80):
                errs = torch.stack([((Ytr[e] - Xtr[e] @ W[k].T) ** 2).mean(1) for k in range(K)], dim=1)
                emit = -args.gamma * errs
                alpha = torch.zeros(40, K, device=device); beta = torch.zeros(40, K, device=device)
                alpha[0] = emit[0] - math.log(K)
                for t in range(1, 40):
                    alpha[t] = emit[t] + torch.logsumexp(alpha[t - 1][:, None] + logT, dim=0)
                for t in range(38, -1, -1):
                    beta[t] = torch.logsumexp(logT + emit[t + 1][None, :] + beta[t + 1][None, :], dim=1)
                post[e] = torch.softmax(alpha + beta, dim=1)
            w = post.reshape(-1, K)
            for k in range(K):
                W[k].copy_(weighted_ridge(Xf, Yf, w[:, k], args.ridge))
    if args.target == "true":
        targets = torch.nn.functional.one_hot(Ktr.reshape(-1), K).float().view(80, 40, K)
    elif args.target == "full":
        targets = post.detach()
    else:
        with torch.no_grad():
            targets = hmm_filter_targets(Xtr, Ytr, W, args.gamma, args.stay)
    H = args.hidden
    router = [
        torch.nn.Parameter(torch.randn(H, 5, device=device) * 0.5),
        torch.nn.Parameter(torch.randn(H, H, device=device) * 0.3),
        torch.nn.Parameter(torch.zeros(H, device=device)),
        torch.nn.Parameter(torch.randn(K, H, device=device) * 0.5),
    ]
    train_router(W, Xtr, Ytr, targets, router, args.epochs, 0.05, args.lambda_aux)
    mse, acc, matched = [], [], []
    for e in range(Xte.shape[0]):
        h = torch.zeros(H, device=device)
        for t in range(Xte.shape[1]):
            h = torch.tanh(Xte[e, t] @ router[0].T + h @ router[1].T + router[2])
            g = torch.softmax(h @ router[3].T, dim=-1)
            pred = sum(g[k] * (W[k] @ Xte[e, t]) for k in range(K))
            mse.append((pred - Yte[e, t]) ** 2)
            acc.append(g.argmax().item())
    # permutation-matched accuracy on test
    from itertools import permutations
    conf = torch.zeros(K, K)
    for e in range(Xte.shape[0]):
        h = torch.zeros(H, device=device)
        for t in range(Xte.shape[1]):
            h = torch.tanh(Xte[e, t] @ router[0].T + h @ router[1].T + router[2])
            g = torch.softmax(h @ router[3].T, dim=-1)
            conf[int(Kte[e, t]), int(g.argmax())] += 1
    best = max(sum(conf[i, p[i]] for i in range(K)).item() for p in permutations(range(K)))
    # Direct causal filter gate (no learned router): use the same online filter
    # that generated the teacher, but at test the gate is f_t itself.
    f = torch.ones(K, device=device) / K
    Tmat = torch.full((K, K), (1.0 - args.stay) / (K - 1), device=device)
    Tmat.fill_diagonal_(args.stay)
    fmse = []; fconf = torch.zeros(K, K, device=device)
    for e in range(Xte.shape[0]):
        f = torch.ones(K, device=device) / K
        for t in range(Xte.shape[1]):
            g = f
            pred = sum(g[k] * (W[k] @ Xte[e, t]) for k in range(K))
            fmse.append((pred - Yte[e, t]) ** 2)
            fconf[int(Kte[e, t]), int(g.argmax())] += 1
            errs = torch.stack([((Yte[e, t] - W[k] @ Xte[e, t]) ** 2).mean() for k in range(K)])
            post = f * torch.softmax(-args.gamma * errs, dim=0)
            post = post / (post.sum() + 1e-8)
            f = post @ Tmat
    fbest = max(sum(fconf[i, p[i]] for i in range(K)).item() for p in permutations(range(K)))
    n_params = sum(p.numel() for p in router) + sum(p.numel() for p in W)
    print(json.dumps({
        "seed": args.seed, "lambda_aux": args.lambda_aux, "hidden": args.hidden,
        "target": args.target,
        "n_params": n_params,
        "router_mse": float(torch.stack(mse).mean().item()),
        "raw_context_acc": sum(conf[i, i] for i in range(K)).item() / (Xte.shape[0] * Xte.shape[1]),
        "matched_context_acc": best / (Xte.shape[0] * Xte.shape[1]),
        "filter_gate_mse": float(torch.stack(fmse).mean().item()),
        "filter_gate_matched_context_acc": fbest / (Xte.shape[0] * Xte.shape[1]),
    }, indent=2))


if __name__ == "__main__":
    main()
