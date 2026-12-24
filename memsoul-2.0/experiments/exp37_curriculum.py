"""E37: curriculum for hidden-context experts + raw router.

Stages:
  1. experts are trained by gradient on the training mode labels (no ridge);
  2. a raw-input recurrent router is trained with experts frozen;
  3. optional low-expert-lr joint fine-tuning.
Test context is always hidden (no cue, no labels).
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


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1]), X.T @ Y).T


def train_experts_supervised(W, Xtr, Ytr, Ktr, epochs, lr):
    K = len(W)
    opt = torch.optim.Adam(W, lr=lr)
    X = Xtr.reshape(-1, 5); Y = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = 0.0
        for k in range(K):
            mask = Kf == k
            if mask.sum() == 0:
                continue
            pred = X[mask] @ W[k].T
            loss = loss + ((pred - Y[mask]) ** 2).mean()
        (loss / K).backward(); opt.step()


def train_router(W, Xtr, Ytr, router, epochs, lr):
    K = len(W); H = router[0].shape[0]
    opt = torch.optim.Adam(router, lr=lr)
    Wd = [w.detach() for w in W]
    for _ in range(epochs):
        opt.zero_grad(); loss = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H)
            for t in range(Xtr.shape[1]):
                h = torch.tanh(Xtr[e, t] @ router[0].T + h @ router[1].T + router[2])
                g = torch.softmax(h @ router[3].T, dim=0)
                pred = sum(g[k] * (Wd[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
        (loss / (Xtr.shape[0] * Xtr.shape[1])).backward(); opt.step()


def train_joint(W, router, Xtr, Ytr, epochs, router_lr, expert_lr):
    K = len(W); H = router[0].shape[0]
    opt = torch.optim.Adam([
        {"params": router, "lr": router_lr},
        {"params": W, "lr": expert_lr},
    ])
    for _ in range(epochs):
        opt.zero_grad(); loss = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H)
            for t in range(Xtr.shape[1]):
                h = torch.tanh(Xtr[e, t] @ router[0].T + h @ router[1].T + router[2])
                g = torch.softmax(h @ router[3].T, dim=0)
                pred = sum(g[k] * (W[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
        (loss / (Xtr.shape[0] * Xtr.shape[1])).backward(); opt.step()


def eval_model(W, W_shared, router, Xte, Yte, Kte):
    K = len(W); H = router[0].shape[0]
    names = ["oracle", "learned_router", "no_memory", "shared"]
    out = {}
    for name in names:
        mse, infer = [], []
        for e in range(Xte.shape[0]):
            h = torch.zeros(H)
            for t in range(Xte.shape[1]):
                if name == "oracle":
                    g = torch.zeros(K); g[int(Kte[e, t])] = 1.0
                elif name == "no_memory":
                    g = torch.ones(K) / K
                elif name == "shared":
                    g = torch.zeros(K); g[0] = 1.0
                else:
                    h = torch.tanh(Xte[e, t] @ router[0].T + h @ router[1].T + router[2])
                    g = torch.softmax(h @ router[3].T, dim=0)
                pred = W_shared @ Xte[e, t] if name == "shared" else sum(g[k] * (W[k] @ Xte[e, t]) for k in range(K))
                mse.append((pred - Yte[e, t]) ** 2)
                if name == "learned_router":
                    infer.append(float(g.argmax() == int(Kte[e, t])))
        out[name] = {
            "all_mse": float(torch.stack(mse).mean().item()),
            "context_acc": float(sum(infer) / len(infer)) if infer else None,
        }
    return out


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, args.noise)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    W = [torch.nn.Parameter(torch.randn(2, 5) * 0.3) for _ in range(K)]
    train_experts_supervised(W, Xtr, Ytr, Ktr, args.warmup_epochs, args.warmup_lr)

    H = args.hidden
    router = [
        torch.nn.Parameter(torch.randn(H, 5) * 0.5),
        torch.nn.Parameter(torch.randn(H, H) * 0.3),
        torch.nn.Parameter(torch.zeros(H)),
        torch.nn.Parameter(torch.randn(K, H) * 0.5),
    ]
    train_router(W, Xtr, Ytr, router, args.router_epochs, args.router_lr)
    out = {"seed": args.seed, "config": vars(args).copy()}
    out["after_router"] = eval_model(W, W_shared, router, Xte, Yte, Kte)
    if args.joint_epochs > 0:
        train_joint(W, router, Xtr, Ytr, args.joint_epochs, args.router_lr, args.expert_lr)
    out["after_joint"] = eval_model(W, W_shared, router, Xte, Yte, Kte)
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=40)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--warmup_epochs", type=int, default=200)
    p.add_argument("--warmup_lr", type=float, default=0.05)
    p.add_argument("--router_epochs", type=int, default=100)
    p.add_argument("--router_lr", type=float, default=0.05)
    p.add_argument("--joint_epochs", type=int, default=100)
    p.add_argument("--expert_lr", type=float, default=0.001)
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
