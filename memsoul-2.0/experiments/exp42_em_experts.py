"""E42: EM-style expert specialization without mode labels.

E-step assigns each training transition to experts by prediction errors;
M-step fits experts with weighted ridge.  After EM we evaluate:
  - oracle gate MSE using true test modes (diagnostic; labels not used in training)
  - a raw-input recurrent router trained with the EM experts frozen.

Goal: address the E35 expert-symmetry/credit-assignment failure without labels.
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
import torch.nn.functional as F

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


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1], device=X.device), X.T @ Y).T


def weighted_ridge(X, Y, w, ridge):
    # w: (N,)
    Xw = X * w[:, None]
    return torch.linalg.solve(Xw.T @ X + ridge * torch.eye(X.shape[1], device=X.device), Xw.T @ Y).T


def raw_router_train(W, Xtr, Ytr, router, epochs, lr):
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
    names = ["oracle", "router", "no_memory", "shared"]
    out = {}
    for name in names:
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
        out[name] = {
            "all_mse": float(torch.stack(mse).mean().item()),
            "context_acc": float(sum(acc) / len(acc)) if acc else None,
        }
    return out


def eval_permuted(W, router, Xte, Yte, Kte):
    """Diagnostic: context labels are identifiable only up to permutation."""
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
    matched_acc = score / len(true_all)
    # matched oracle gate: true mode i -> expert perm[i]
    matched_mse = []
    for pk, true, target in zip(pk_all, true_all, target_all):
        matched_mse.append((pk[perm[true]] - target) ** 2)
    return {
        "permutation": list(perm),
        "matched_context_acc": matched_acc,
        "matched_oracle_mse": float(torch.stack(matched_mse).mean().item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=40)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--em_iters", type=int, default=20)
    p.add_argument("--gamma", type=float, default=10.0)
    p.add_argument("--router_epochs", type=int, default=100)
    p.add_argument("--router_lr", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=16)
    args = p.parse_args()
    set_seed(args.seed)
    device_name = os.environ.get("MEMSOUL_DEVICE", "cpu").lower()
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("MEMSOUL_DEVICE=cuda requested but CUDA is unavailable")
    device = torch.device(device_name)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, args.noise)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    W = [torch.nn.Parameter(torch.randn(2, 5, device=device) * 0.3) for _ in range(K)]
    for it in range(args.em_iters):
        with torch.no_grad():
            errs = torch.stack([((Yf - Xf @ W[k].T) ** 2).mean(1) for k in range(K)], dim=1)
            r = torch.softmax(-args.gamma * errs, dim=1)
            for k in range(K):
                W[k].copy_(weighted_ridge(Xf, Yf, r[:, k], args.ridge))
        print(f"em {it} mse {((r * errs).sum(1).mean()).item():.5f}", file=sys.stderr, flush=True)

    # diagnostics: pure expert MSE and oracle gate on test
    with torch.no_grad():
        expert_mse = []
        for k in range(K):
            expert_mse.append(((Xte.reshape(-1, 5) @ W[k].T - Yte.reshape(-1, 2)) ** 2).mean().item())
    out = {"seed": args.seed, "device": str(device), "config": vars(args).copy(), "expert_mse": expert_mse}

    H = args.hidden
    router = [
        torch.nn.Parameter(torch.randn(H, 5, device=device) * 0.5),
        torch.nn.Parameter(torch.randn(H, H, device=device) * 0.3),
        torch.nn.Parameter(torch.zeros(H, device=device)),
        torch.nn.Parameter(torch.randn(K, H, device=device) * 0.5),
    ]
    raw_router_train(W, Xtr, Ytr, router, args.router_epochs, args.router_lr)
    out.update(eval_router(W, W_shared, router, Xte, Yte, Kte))
    out["permuted"] = eval_permuted(W, router, Xte, Yte, Kte)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
