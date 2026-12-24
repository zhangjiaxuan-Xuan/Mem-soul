"""E32: continuous hidden-context inference without cues.

The true mode switches every few steps but is never observed.  Experts W_k are
fit from training data with mode labels; at test the activation core keeps a
fast mode posterior h updated by the experts' prediction errors (a Bayes-like
fast trace).  We train the filter's error sharpness gamma and leak alpha and
compare with oracle context, no memory, and a shared operator.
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


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, args.noise)
    K = 3
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge) for k in range(K)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)

    log_gamma = torch.nn.Parameter(torch.tensor(math.log(10.0)))
    logit_alpha = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([log_gamma, logit_alpha], lr=args.lr)
    for _ in range(args.epochs):
        opt.zero_grad()
        gamma = F.softplus(log_gamma); alpha = torch.sigmoid(logit_alpha)
        loss = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.ones(K) / K
            for t in range(Xtr.shape[1]):
                phi = Xtr[e, t]
                pred = sum(h[k] * (W[k] @ phi) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
                errs = torch.stack([((Ytr[e, t] - W[k] @ phi) ** 2).mean() for k in range(K)])
                lik = torch.softmax(-gamma * errs, dim=0)
                h = h * lik
                h = h / (h.sum() + 1e-8)
                h = (1.0 - alpha) * h + alpha / K
        (loss / (Xtr.shape[0] * Xtr.shape[1])).backward(); opt.step()

    gamma = F.softplus(log_gamma).detach(); alpha = torch.sigmoid(logit_alpha).detach()
    out = {"seed": args.seed, "config": vars(args).copy(),
           "gamma": float(gamma), "alpha": float(alpha)}

    names = ["oracle", "filter", "no_memory", "shared", "filter_local"]
    for name in names:
        Wl = [w.clone() for w in W]; Ws = W_shared.clone()
        all_mse, infer = [], []
        for e in range(Xte.shape[0]):
            h = torch.ones(K) / K
            for t in range(Xte.shape[1]):
                phi = Xte[e, t]
                if name.startswith("oracle"):
                    g = torch.zeros(K); g[int(Kte[e, t])] = 1.0
                elif name == "no_memory":
                    g = torch.ones(K) / K
                elif name == "shared":
                    g = torch.zeros(K); g[0] = 1.0
                else:
                    g = h
                if name == "shared":
                    pred = Ws @ phi
                else:
                    pred = sum(g[k] * (Wl[k] @ phi) for k in range(K))
                err = Yte[e, t] - pred
                all_mse.append((pred - Yte[e, t]) ** 2)
                if name in ["filter", "filter_local"]:
                    infer.append(float(h.argmax() == int(Kte[e, t])))
                    errs = torch.stack([((Yte[e, t] - Wl[k] @ phi) ** 2).mean() for k in range(K)])
                    lik = torch.softmax(-gamma * errs, dim=0)
                    h = h * lik
                    h = h / (h.sum() + 1e-8)
                    h = (1.0 - alpha) * h + alpha / K
                if name == "filter_local":
                    for k in range(K):
                        if g[k] > 0:
                            Wl[k] = Wl[k] + args.eta * g[k] * torch.outer(err, phi)
                if name == "shared":
                    Ws = Ws + args.eta * torch.outer(err, phi)
        out[name] = {
            "all_mse": float(torch.stack(all_mse).mean().item()),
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
