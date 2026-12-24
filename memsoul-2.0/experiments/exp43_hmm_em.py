"""E43: HMM-EM for temporal expert specialization (no mode labels).

E42 assigned each transition independently to experts; here the E-step uses a
sticky hidden-Markov transition prior over the sequence, so responsibilities
are temporally coherent.  M-step fits experts by weighted ridge.  Test-time
inference uses a raw-input recurrent router (labels are never used in training).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed); np.random.seed(seed)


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


def weighted_ridge(X, Y, w, ridge):
    Xw = X * w[:, None]
    return torch.linalg.solve(Xw.T @ X + ridge * torch.eye(X.shape[1], device=X.device), Xw.T @ Y).T


def hmm_posteriors(X, Y, W, gamma, stay=0.8):
    # returns (n_episodes, horizon, K) responsibilities
    K = len(W)
    n_ep, T = X.shape[:2]
    device = X.device
    Tmat = torch.full((K, K), (1.0 - stay) / (K - 1), device=device)
    Tmat.fill_diagonal_(stay)
    logT = torch.log(Tmat + 1e-8)
    posts = torch.zeros(n_ep, T, K, device=device)
    for e in range(n_ep):
        errs = torch.stack([((Y[e] - X[e] @ W[k].T) ** 2).mean(1) for k in range(K)], dim=1)
        emit = -gamma * errs  # (T,K) log-likelihood up to constant
        alpha = torch.zeros(T, K, device=device)
        alpha[0] = emit[0] - math.log(K)
        for t in range(1, T):
            # alpha[t,k] = emit[t,k] + logsumexp(alpha[t-1,:] + logT[:,k])
            alpha[t] = emit[t] + torch.logsumexp(alpha[t - 1][:, None] + logT, dim=0)
        beta = torch.zeros(T, K, device=device)
        for t in range(T - 2, -1, -1):
            beta[t] = torch.logsumexp(logT + emit[t + 1][None, :] + beta[t + 1][None, :], dim=1)
        logpost = alpha + beta
        posts[e] = torch.softmax(logpost, dim=1)
    return posts


def train_raw_router(W, Xtr, Ytr, router, epochs, lr):
    K = len(W); H = router[0].shape[0]
    device = W[0].device
    opt = torch.optim.Adam(router, lr=lr)
    Wd = [w.detach() for w in W]
    for _ in range(epochs):
        opt.zero_grad(); loss = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H, device=device)
            for t in range(Xtr.shape[1]):
                h = torch.tanh(Xtr[e, t] @ router[0].T + h @ router[1].T + router[2])
                g = torch.softmax(h @ router[3].T, dim=0)
                pred = sum(g[k] * (Wd[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
        (loss / (Xtr.shape[0] * Xtr.shape[1])).backward(); opt.step()


def eval_router(W, W_shared, router, Xte, Yte, Kte):
    K = len(W); H = router[0].shape[0]
    device = W[0].device
    out = {}
    for name in ["oracle", "router", "no_memory", "shared"]:
        mse, acc = [], []
        for e in range(Xte.shape[0]):
            h = torch.zeros(H, device=device)
            for t in range(Xte.shape[1]):
                if name == "oracle":
                    g = torch.zeros(K, device=device); g[int(Kte[e, t])] = 1.0
                elif name == "no_memory":
                    g = torch.ones(K) / K
                elif name == "shared":
                    g = torch.zeros(K, device=device); g[0] = 1.0
                else:
                    h = torch.tanh(Xte[e, t] @ router[0].T + h @ router[1].T + router[2])
                    g = torch.softmax(h @ router[3].T, dim=0)
                pred = W_shared @ Xte[e, t] if name == "shared" else sum(g[k] * (W[k] @ Xte[e, t]) for k in range(K))
                mse.append((pred - Yte[e, t]) ** 2)
                if name == "router":
                    acc.append(float(g.argmax() == int(Kte[e, t])))
        out[name] = {"all_mse": float(torch.stack(mse).mean().item()),
                     "context_acc": float(sum(acc) / len(acc)) if acc else None}
    return out


def eval_permuted(W, router, Xte, Yte, Kte):
    K = len(W); H = router[0].shape[0]
    device = W[0].device
    conf = torch.zeros(K, K, device=device)
    pk_all, true_all, target_all = [], [], []
    for e in range(Xte.shape[0]):
        h = torch.zeros(H, device=device)
        for t in range(Xte.shape[1]):
            h = torch.tanh(Xte[e, t] @ router[0].T + h @ router[1].T + router[2])
            g = torch.softmax(h @ router[3].T, dim=0)
            true_all.append(int(Kte[e, t]))
            conf[int(Kte[e, t]), int(g.argmax())] += 1
            pk_all.append(torch.stack([W[k] @ Xte[e, t] for k in range(K)]))
            target_all.append(Yte[e, t])
    best = None
    for perm in itertools.permutations(range(K)):
        score = sum(conf[i, perm[i]] for i in range(K)).item()
        if best is None or score > best[0]:
            best = (score, perm)
    score, perm = best
    matched = []
    for pk, true, target in zip(pk_all, true_all, target_all):
        matched.append((pk[perm[true]] - target) ** 2)
    return {
        "permutation": list(perm),
        "matched_context_acc": score / len(true_all),
        "matched_oracle_mse": float(torch.stack(matched).mean().item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--em_iters", type=int, default=20)
    p.add_argument("--gamma", type=float, default=200.0)
    p.add_argument("--stay", type=float, default=0.8)
    p.add_argument("--ridge", type=float, default=1e-2)
    args = p.parse_args()
    set_seed(args.seed)
    device_name = os.environ.get("MEMSOUL_DEVICE", "cpu").lower()
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("MEMSOUL_DEVICE=cuda requested but CUDA is unavailable")
    device = torch.device(device_name)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, 40, 0.05)
    Xte, Yte, Kte = make_data(args.seed + 22, 40, 40, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [torch.nn.Parameter(torch.randn(2, 5, device=device) * 0.3) for _ in range(K)]
    for it in range(args.em_iters):
        with torch.no_grad():
            post = hmm_posteriors(Xtr, Ytr, W, args.gamma, args.stay)
            w = post.reshape(-1, K)
            for k in range(K):
                W[k].copy_(weighted_ridge(Xf, Yf, w[:, k], args.ridge))
        print(f"hmm-em {it}", file=sys.stderr, flush=True)
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    H = 16
    router = [
        torch.nn.Parameter(torch.randn(H, 5, device=device) * 0.5),
        torch.nn.Parameter(torch.randn(H, H, device=device) * 0.3),
        torch.nn.Parameter(torch.zeros(H, device=device)),
        torch.nn.Parameter(torch.randn(K, H, device=device) * 0.5),
    ]
    train_raw_router(W, Xtr, Ytr, router, 100, 0.05)
    out = {"seed": args.seed, "device": str(device), "config": vars(args).copy()}
    out.update(eval_router(W, W_shared, router, Xte, Yte, Kte))
    out["permuted"] = eval_permuted(W, router, Xte, Yte, Kte)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def fit_ridge(X, Y, ridge):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1], device=X.device), X.T @ Y).T


if __name__ == "__main__":
    main()
