"""E29: continuous world with transient context cues and fast trace.

Switching linear dynamics (2D state/action, 3 modes).  The true context is
hidden except for a one-hot cue at the beginning of each context segment; after
the cue, the model must remember it.  Experts W_k are fit offline from true
context; we train only a fast-trace gate (decay lambda and sharpness beta) and
compare:
  - oracle context
  - fast-trace gate (learned)
  - no-memory gate (cue only, uniform otherwise)
  - shared single W.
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


def simulate(A, B, b, horizon, noise, g, seg=5):
    x = torch.randn(2, generator=g) * 0.5
    xs, ys, cues, ctxs = [], [], [], []
    for t in range(horizon):
        k = (t // seg) % len(A)
        u = torch.randn(2, generator=g) * 0.5
        phi = torch.cat([x, u, torch.ones(1)])
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
        cue = torch.zeros(len(A)); cue[k] = 1.0 if t % seg == 0 else 0.0
        xs.append(phi); ys.append(x_next); cues.append(cue); ctxs.append(k)
        x = x_next
    return torch.stack(xs), torch.stack(ys), torch.stack(cues), torch.tensor(ctxs)


def make_dataset(seed, episodes, horizon, noise, seg=5):
    A, B, b = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, C, K = [], [], [], []
    for _ in range(episodes):
        x, y, c, k = simulate(A, B, b, horizon, noise, g, seg)
        X.append(x); Y.append(y); C.append(c); K.append(k)
    return torch.stack(X), torch.stack(Y), torch.stack(C), torch.stack(K), (A, B, b)


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1]), X.T @ Y).T


def mae(pred, target):
    return float((pred - target).pow(2).mean().item())


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ctr, Ktr, _ = make_dataset(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Cte, Kte, _ = make_dataset(args.seed + 22, args.test_episodes, args.horizon, args.noise)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge) for k in range(K)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)

    # Train fast-trace gate: lambda (decay), beta (gate sharpness)
    log_lambda = torch.nn.Parameter(torch.tensor(math.log(0.9)))
    log_beta = torch.nn.Parameter(torch.tensor(math.log(5.0)))
    opt = torch.optim.Adam([log_lambda, log_beta], lr=args.lr)
    for _ in range(args.epochs):
        opt.zero_grad()
        lam = torch.sigmoid(log_lambda)
        beta = F.softplus(log_beta)
        loss = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(K)
            for t in range(Xtr.shape[1]):
                h = h * lam
                h = h * (1.0 - Ctr[e, t]) + Ctr[e, t]
                g = torch.softmax(beta * h, dim=0)
                pred = sum(g[k] * (W[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
        loss = loss / (Xtr.shape[0] * Xtr.shape[1])
        loss.backward(); opt.step()

    lam = torch.sigmoid(log_lambda).detach()
    beta = F.softplus(log_beta).detach()
    out = {"seed": args.seed, "config": vars(args).copy(), "lambda": float(lam), "beta": float(beta)}

    for name in ["oracle", "fast_trace", "no_memory", "shared"]:
        mses, mses_nocue = [], []
        for e in range(Xte.shape[0]):
            h = torch.zeros(K)
            for t in range(Xte.shape[1]):
                if name == "oracle":
                    g = torch.zeros(K); g[int(Kte[e, t])] = 1.0
                elif name == "no_memory":
                    g = Cte[e, t] if Cte[e, t].sum() > 0 else torch.ones(K) / K
                elif name == "fast_trace":
                    h = h * lam
                    h = h * (1.0 - Cte[e, t]) + Cte[e, t]
                    g = torch.softmax(beta * h, dim=0)
                else:
                    g = torch.zeros(K); g[0] = 1.0
                if name == "shared":
                    pred = W_shared @ Xte[e, t]
                else:
                    pred = sum(g[k] * (W[k] @ Xte[e, t]) for k in range(K))
                mse = ((pred - Yte[e, t]) ** 2).mean()
                mses.append(mse)
                if Cte[e, t].sum() == 0:
                    mses_nocue.append(mse)
        out[name] = {
            "all_mse": float(torch.stack(mses).mean().item()),
            "no_cue_mse": float(torch.stack(mses_nocue).mean().item()),
        }
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=40)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.05)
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
