"""E36: joint experts + router with load-balancing and diversity auxiliaries.

E35 from random init collapsed experts.  This variant adds (a) a gate load
balancing term and (b) an expert-weight diversity term, with no mode labels.
Test context remains hidden.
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


def expert_errors(W, phi, y):
    return torch.stack([((y - W[k] @ phi) ** 2).mean() for k in range(len(W))])


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, args.noise)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    if args.init == "ridge":
        W = [torch.nn.Parameter(fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge)) for k in range(K)]
    else:
        W = [torch.nn.Parameter(torch.randn(2, 5) * 0.3) for _ in range(K)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    H = args.hidden

    We = torch.nn.Parameter(torch.randn(H, 5) * 0.5)
    Wh = torch.nn.Parameter(torch.randn(H, H) * 0.3)
    bh = torch.nn.Parameter(torch.zeros(H))
    V = torch.nn.Parameter(torch.randn(K, H) * 0.5)
    opt = torch.optim.Adam([We, Wh, bh, V] + W, lr=args.lr)

    for _ in range(args.epochs):
        opt.zero_grad()
        loss = 0.0
        g_sum = torch.zeros(K)
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H)
            for t in range(Xtr.shape[1]):
                inp = Xtr[e, t]
                h = torch.tanh(inp @ We.T + h @ Wh.T + bh)
                g = torch.softmax(h @ V.T, dim=0)
                pred = sum(g[k] * (W[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
                g_sum = g_sum + g
        n_steps = Xtr.shape[0] * Xtr.shape[1]
        mse = loss / n_steps
        mean_g = g_sum / n_steps
        balance = (mean_g ** 2).sum()
        Wmat = torch.stack([w.reshape(-1) for w in W])
        Wn = F.normalize(Wmat, dim=1)
        cos = Wn @ Wn.T
        off = cos - torch.eye(K)
        diversity = (off ** 2).sum() / (K * K - K)
        (mse + args.lambda_bal * balance + args.lambda_div * diversity).backward()
        opt.step()

    out = {"seed": args.seed, "config": vars(args).copy()}
    names = ["oracle", "learned_router", "no_memory", "shared"]
    for name in names:
        Wl = [w.clone() for w in W]; Ws = W_shared.clone()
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
                    h = torch.tanh(Xte[e, t] @ We.T + h @ Wh.T + bh)
                    g = torch.softmax(h @ V.T, dim=0)
                pred = Ws @ Xte[e, t] if name == "shared" else sum(g[k] * (Wl[k] @ Xte[e, t]) for k in range(K))
                mse.append((pred - Yte[e, t]) ** 2)
                if name == "learned_router":
                    infer.append(float(g.argmax() == int(Kte[e, t])))
        out[name] = {
            "all_mse": float(torch.stack(mse).mean().item()),
            "context_acc": float(sum(infer) / len(infer)) if infer else None,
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
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--init", choices=["ridge", "random"], default="ridge")
    p.add_argument("--lambda_bal", type=float, default=0.1)
    p.add_argument("--lambda_div", type=float, default=0.01)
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
