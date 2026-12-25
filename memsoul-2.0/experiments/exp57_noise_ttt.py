"""E53: hidden context + test-time local adaptation under drift.

Same hidden-context switching linear task as E43-E48, but mid-episode dynamics
drift.  Compare:
  - activation core (HMM-EM experts + causal-filter teacher + GRU H=8 router)
    frozen vs online local expert updates;
  - standard Tiny Transformer trained on clean, frozen at test.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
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


def make_data(seed, episodes, horizon, noise, drift=False):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, K = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % 3
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            if drift and t >= horizon // 2:
                A, B, b = A1, B1, b1
            else:
                A, B, b = A0, B0, b0
            nxt = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k)
            x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(K)


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1]), X.T @ Y).T


def weighted_ridge(X, Y, w, ridge):
    Xw = X * w[:, None]
    return torch.linalg.solve(Xw.T @ X + ridge * torch.eye(X.shape[1]), Xw.T @ Y).T


def hmm_filter_targets(X, Y, W, gamma, stay=0.8):
    K = len(W); n_ep, T = X.shape[:2]; device = X.device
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


class GRURouter(nn.Module):
    def __init__(self, H, K):
        super().__init__()
        self.cell = nn.GRUCell(5, H)
        self.gate = nn.Linear(H, K)

    def forward(self, x, h):
        h = self.cell(x, h)
        return h, torch.softmax(self.gate(h), dim=-1)


def train_router(W, Xtr, Ytr, targets, router, epochs=100, lr=0.05, lambda_aux=0.01):
    K = len(W); H = router.cell.hidden_size
    opt = torch.optim.Adam(router.parameters(), lr=lr)
    Wd = [w.detach() for w in W]
    for _ in range(epochs):
        opt.zero_grad(); loss = 0.0; aux = 0.0
        for e in range(Xtr.shape[0]):
            h = torch.zeros(H, device=Xtr.device)
            for t in range(Xtr.shape[1]):
                h, g = router(Xtr[e, t], h)
                pred = sum(g[k] * (Wd[k] @ Xtr[e, t]) for k in range(K))
                loss = loss + ((pred - Ytr[e, t]) ** 2).mean()
                aux = aux - (targets[e, t] * torch.log(g + 1e-8)).sum()
        (loss / (Xtr.shape[0] * Xtr.shape[1]) + lambda_aux * aux / (Xtr.shape[0] * Xtr.shape[1])).backward()
        opt.step()


class Block(nn.Module):
    def __init__(self, d, nhead):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.ffn(self.ln2(x))


class TinyTransformer(nn.Module):
    def __init__(self, horizon, d=32, nhead=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(5, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, nhead) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.inp(x) + self.pos[:, :T]
        for b in self.blocks:
            h = b(h, mask)
        return self.out(self.ln(h))


def train_transformer(X, Y, seed, epochs=500):
    set_seed(seed)
    m = TinyTransformer(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((m(X) - Y) ** 2).mean(); loss.backward(); opt.step()
    return m



def ttt_eval(model, X, Y, lr=1e-4, scope="full"):
    total = 0.0; n = 0
    for e in range(X.shape[0]):
        m = copy.deepcopy(model)
        params = m.out.parameters() if scope == "out" else m.parameters()
        opt = torch.optim.Adam(params, lr=lr)
        for t in range(X.shape[1]):
            pred = m(X[e:e+1, :t + 1])[0, -1]
            sq = (pred - Y[e, t]) ** 2
            total += float(sq.sum().detach()); n += 2
            opt.zero_grad(); sq.mean().backward(); opt.step()
    return total / n

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--ttt_lr", type=float, default=1e-4)
    args = p.parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, 40, 0.05, drift=False)
    Xte, Yte, Kte = make_data(args.seed + 22, 40, 40, 0.05, drift=False)
    Xdr, Ydr, Kdr = make_data(args.seed + 33, 40, 40, 0.05, drift=True)
    g = torch.Generator(); g.manual_seed(args.seed + 999)
    Xnoise = Xte.clone(); Xnoise[:, :, :2] = Xnoise[:, :, :2] + 0.1 * torch.randn(Xnoise[:, :, :2].shape, generator=g)
    Xmask = Xte.clone(); Xmask[:, :, 1] = 0.0
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    Xdr, Ydr, Kdr = Xdr.to(device), Ydr.to(device), Kdr.to(device)
    K = 3; Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    W = [torch.nn.Parameter(torch.randn(2, 5, device=device) * 0.3) for _ in range(K)]
    # HMM-EM experts on clean dynamics
    for _ in range(20):
        with torch.no_grad():
            Tmat = torch.full((K, K), 0.1, device=device); Tmat.fill_diagonal_(0.8); logT = torch.log(Tmat + 1e-8)
            post = torch.zeros(80, 40, K, device=device)
            for e in range(80):
                errs = torch.stack([((Ytr[e] - Xtr[e] @ W[k].T) ** 2).mean(1) for k in range(K)], dim=1)
                emit = -200.0 * errs
                alpha = torch.zeros(40, K, device=device); beta = torch.zeros(40, K, device=device)
                alpha[0] = emit[0] - math.log(K)
                for t in range(1, 40):
                    alpha[t] = emit[t] + torch.logsumexp(alpha[t - 1][:, None] + logT, dim=0)
                for t in range(38, -1, -1):
                    beta[t] = torch.logsumexp(logT + emit[t + 1][None, :] + beta[t + 1][None, :], dim=1)
                post[e] = torch.softmax(alpha + beta, dim=1)
            w = post.reshape(-1, K)
            for k in range(K):
                W[k].copy_(weighted_ridge(Xf, Yf, w[:, k], 1e-2))
    with torch.no_grad():
        targets = hmm_filter_targets(Xtr, Ytr, W, 200.0, 0.8)
    router = GRURouter(args.hidden, K).to(device)
    train_router(W, Xtr, Ytr, targets, router)
    def activation_eval(X, Y, online):
        Wl = [w.clone() for w in W]; sq = []
        for e in range(X.shape[0]):
            h = torch.zeros(args.hidden, device=device)
            for t in range(X.shape[1]):
                h, g = router(X[e, t], h)
                pred = sum(g[k] * (Wl[k] @ X[e, t]) for k in range(K))
                sq.append((pred - Y[e, t]) ** 2)
                if online:
                    for k in range(K):
                        Wl[k] = Wl[k] + args.eta * g[k] * torch.outer(Y[e, t] - pred, X[e, t])
        return float(torch.stack(sq).mean().item())
    tf = train_transformer(Xtr, Ytr, args.seed, args.epochs)
    with torch.no_grad():
        tf_clean = float(((tf(Xte) - Yte) ** 2).mean().item())
        tf_drift = float(((tf(Xdr) - Ydr) ** 2).mean().item())
        tf_noise = float(((tf(Xnoise) - Yte) ** 2).mean().item())
        tf_mask = float(((tf(Xmask) - Yte) ** 2).mean().item())
    out = {
        "seed": args.seed, "device": str(device),
        "transformer_clean": tf_clean, "transformer_drift": tf_drift,
        "activation_frozen_clean": activation_eval(Xte, Yte, False),
        "activation_online_clean": activation_eval(Xte, Yte, True),
        "activation_frozen_drift": activation_eval(Xdr, Ydr, False),
        "activation_online_drift": activation_eval(Xdr, Ydr, True),
        "transformer_noise": tf_noise, "transformer_mask": tf_mask,
        "activation_frozen_noise": activation_eval(Xnoise, Yte, False),
        "activation_online_noise": activation_eval(Xnoise, Yte, True),
        "activation_frozen_mask": activation_eval(Xmask, Yte, False),
        "activation_online_mask": activation_eval(Xmask, Yte, True),
        "ttt_noise": ttt_eval(tf, Xnoise, Yte, args.ttt_lr),
        "ttt_mask": ttt_eval(tf, Xmask, Yte, args.ttt_lr),
        "ttt_lr": args.ttt_lr,
    }
    import json
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
