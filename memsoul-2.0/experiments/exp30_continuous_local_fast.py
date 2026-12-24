"""E30: continuous world with fast-trace context + online local adaptation +
mid-episode dynamics drift.

Combines E28 (online local expert adaptation) and E29 (transient cue + fast
trace).  The context cue appears only at segment starts; fast trace keeps the
context; online local updates adapt experts after drift.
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
    A0 = [0.9 * rotation(a) for a in angles]
    B0 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(k_modes)]
    b0 = [torch.randn(2, generator=g) * 0.05 for _ in range(k_modes)]
    A1 = [0.85 * rotation(a + 0.5) for a in angles]
    B1 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(k_modes)]
    b1 = [torch.randn(2, generator=g) * 0.05 for _ in range(k_modes)]
    return (A0, B0, b0), (A1, B1, b1)


def simulate(A, B, b, horizon, noise, g, seg=5, drift_at=None):
    x = torch.randn(2, generator=g) * 0.5
    X, Y, C, K = [], [], [], []
    for t in range(horizon):
        k = (t // seg) % len(A)
        u = torch.randn(2, generator=g) * 0.5
        phi = torch.cat([x, u, torch.ones(1)])
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
        cue = torch.zeros(len(A)); cue[k] = 1.0 if t % seg == 0 else 0.0
        X.append(phi); Y.append(x_next); C.append(cue); K.append(k)
        x = x_next
    return torch.stack(X), torch.stack(Y), torch.stack(C), torch.tensor(K)


def make_data(seed, episodes, horizon, noise, drift=False, seg=5):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, C, K = [], [], [], []
    half = horizon // 2
    for _ in range(episodes):
        if not drift:
            x, y, c, k = simulate(A0, B0, b0, horizon, noise, g, seg)
        else:
            # one continuous trajectory; dynamics switch at half
            xcur = torch.randn(2, generator=g) * 0.5
            xx, yy, cc, kk = [], [], [], []
            for t in range(horizon):
                kk_t = (t // seg) % len(A0)
                u = torch.randn(2, generator=g) * 0.5
                phi = torch.cat([xcur, u, torch.ones(1)])
                At, Bt, bt = (A0, B0, b0) if t < half else (A1, B1, b1)
                xnext = At[kk_t] @ xcur + Bt[kk_t] @ u + bt[kk_t] + noise * torch.randn(2, generator=g)
                cue = torch.zeros(len(A0)); cue[kk_t] = 1.0 if t % seg == 0 else 0.0
                xx.append(phi); yy.append(xnext); cc.append(cue); kk.append(kk_t)
                xcur = xnext
            x = torch.stack(xx); y = torch.stack(yy); c = torch.stack(cc); k = torch.tensor(kk)
        X.append(x); Y.append(y); C.append(c); K.append(k)
    return torch.stack(X), torch.stack(Y), torch.stack(C), torch.stack(K)


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1]), X.T @ Y).T


def train_fast_gate(X, Y, C, W, epochs, lr):
    K = 3
    log_lambda = torch.nn.Parameter(torch.tensor(math.log(0.9)))
    log_beta = torch.nn.Parameter(torch.tensor(math.log(5.0)))
    opt = torch.optim.Adam([log_lambda, log_beta], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        lam = torch.sigmoid(log_lambda); beta = F.softplus(log_beta)
        loss = 0.0
        for e in range(X.shape[0]):
            h = torch.zeros(K)
            for t in range(X.shape[1]):
                h = h * lam
                h = h * (1.0 - C[e, t]) + C[e, t]
                g = torch.softmax(beta * h, dim=0)
                pred = sum(g[k] * (W[k] @ X[e, t]) for k in range(K))
                loss = loss + ((pred - Y[e, t]) ** 2).mean()
        loss = loss / (X.shape[0] * X.shape[1])
        loss.backward(); opt.step()
    return torch.sigmoid(log_lambda).detach(), F.softplus(log_beta).detach()


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ctr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, args.noise, drift=False)
    Xte, Yte, Cte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, args.noise, drift=True)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge) for k in range(K)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    lam, beta = train_fast_gate(Xtr, Ytr, Ctr, W, args.epochs, args.lr)
    out = {"seed": args.seed, "config": vars(args).copy(), "lambda": float(lam), "beta": float(beta)}
    half = args.horizon // 2

    names = ["oracle_frozen", "oracle_local", "fast_frozen", "fast_local",
             "no_memory", "shared_online"]
    for name in names:
        Wl = [w.clone() for w in W]
        Ws = W_shared.clone()
        pre, post, nocue = [], [], []
        for e in range(Xte.shape[0]):
            h = torch.zeros(K)
            for t in range(Xte.shape[1]):
                if name.startswith("oracle"):
                    g = torch.zeros(K); g[int(Kte[e, t])] = 1.0
                elif name == "fast_frozen" or name == "fast_local":
                    h = h * lam
                    h = h * (1.0 - Cte[e, t]) + Cte[e, t]
                    g = torch.softmax(beta * h, dim=0)
                elif name == "no_memory":
                    g = Cte[e, t] if Cte[e, t].sum() > 0 else torch.ones(K) / K
                else:
                    g = torch.zeros(K); g[0] = 1.0
                if name == "shared_online":
                    pred = Ws @ Xte[e, t]
                else:
                    pred = sum(g[k] * (Wl[k] @ Xte[e, t]) for k in range(K))
                err = Yte[e, t] - pred
                sq = (pred - Yte[e, t]) ** 2
                (pre if t < half else post).append(sq.mean())
                if Cte[e, t].sum() == 0:
                    nocue.append(sq.mean())
                if name.endswith("local"):
                    for k in range(K):
                        if g[k] > 0:
                            Wl[k] = Wl[k] + args.eta * g[k] * torch.outer(err, Xte[e, t])
                elif name == "shared_online":
                    Ws = Ws + args.eta * torch.outer(err, Xte[e, t])
        out[name] = {
            "pre_mse": float(torch.stack(pre).mean().item()),
            "post_mse": float(torch.stack(post).mean().item()),
            "no_cue_mse": float(torch.stack(nocue).mean().item()),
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
    p.add_argument("--eta", type=float, default=0.05)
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
