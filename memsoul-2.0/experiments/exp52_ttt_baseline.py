"""E52: test-time training (TTT) baseline on the online drift task.

Compares the standard Transformer frozen vs online TTT (last layer or all
parameters) on clean/drift dynamics.  Activation results are kept as reference.
  - activation experts are fit on clean dynamics, test-time local updates adapt
    the active mode expert after each observed transition;
  - Transformer is trained on clean sequences and frozen at test.
  - clean vs mid-episode drift (A,B switch after T/2).
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from pathlib import Path
import itertools

import torch
import torch.nn as nn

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
    A1 = [0.85 * rotation(a + 0.5) for a in angles]
    B1 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(k_modes)]
    return (A0, B0), (A1, B1)


def simulate(A, B, horizon, noise, g, seg=5, drift_at=None, A1=None, B1=None):
    x = torch.randn(2, generator=g) * 0.5
    X, Y, K = [], [], []
    for t in range(horizon):
        k = (t // seg) % 3
        u = torch.randn(2, generator=g) * 0.5
        cue = nn.functional.one_hot(torch.tensor(k), num_classes=3).float()
        phi = torch.cat([x, u, cue])
        At, Bt = (A, B) if drift_at is None or t < drift_at else (A1, B1)
        x_next = At[k] @ x + Bt[k] @ u + noise * torch.randn(2, generator=g)
        X.append(phi); Y.append(x_next); K.append(k)
        x = x_next
    return torch.stack(X), torch.stack(Y), torch.tensor(K)


def make_data(seed, episodes, horizon, noise, drift=False):
    (A0, B0), (A1, B1) = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, K = [], [], []
    for _ in range(episodes):
        if drift:
            x0, y0, k0 = simulate(A0, B0, horizon // 2, noise, g)
            # continue from the last state of the first half with drift dynamics
            # easier: rerun one continuous trajectory
            pass
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % 3
            u = torch.randn(2, generator=g) * 0.5
            cue = nn.functional.one_hot(torch.tensor(k), num_classes=3).float()
            phi = torch.cat([x, u, cue])
            At, Bt = (A0, B0)
            if drift and t >= horizon // 2:
                At, Bt = (A1, B1)
            x_next = At[k] @ x + Bt[k] @ u + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(x_next); ks.append(k)
            x = x_next
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(K)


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
        self.inp = nn.Linear(7, d)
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


def train_transformer(Xtr, Ytr, seed, epochs=500):
    set_seed(seed)
    m = TinyTransformer(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((m(Xtr) - Ytr) ** 2).mean()
        loss.backward(); opt.step()
    return m


def fit_ridge(X, Y):
    return torch.linalg.solve(X.T @ X + 1e-2 * torch.eye(X.shape[1]), X.T @ Y).T



def ttt_eval(model, X, Y, lr, scope="out"):
    total = 0.0; n = 0
    for e in range(X.shape[0]):
        m = copy.deepcopy(model)
        params = m.out.parameters() if scope == "out" else m.parameters()
        opt = torch.optim.Adam(params, lr=lr)
        for t in range(X.shape[1]):
            prefix = X[e:e+1, :t + 1]
            pred = m(prefix)[0, -1]
            sq = (pred - Y[e, t]) ** 2
            total += float(sq.sum().detach())
            n += 2
            opt.zero_grad(); sq.mean().backward(); opt.step()
    return total / n

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--ttt_scope", choices=["out", "full"], default="out")
    p.add_argument("--ttt_lr", type=float, default=1e-3)
    args = p.parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, 40, 0.05, drift=False)
    Xte, Yte, Kte = make_data(args.seed + 22, 40, 40, 0.05, drift=False)
    Xdr, Ydr, Kdr = make_data(args.seed + 33, 40, 40, 0.05, drift=True)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    Xdr, Ydr, Kdr = Xdr.to(device), Ydr.to(device), Kdr.to(device)
    # activation experts: use x,u,1 features (ignore cue)
    def feat(X):
        return torch.cat([X[:, :, :4], torch.ones(len(X), X.shape[1], 1)], dim=-1)
    Ftr = feat(Xtr).reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [fit_ridge(Ftr[Kf == k], Yf[Kf == k]) for k in range(3)]
    Ws = fit_ridge(Ftr, Yf)
    def act_eval(X, Y, K, online):
        Wl = [w.clone() for w in W]; mse = []
        for e in range(len(X)):
            for t in range(X.shape[1]):
                k = int(K[e, t]); phi = feat(X[e:e+1])[:, t]
                pred = Wl[k] @ phi[0]
                mse.append((pred - Y[e, t]) ** 2)
                if online:
                    Wl[k] = Wl[k] + args.eta * torch.outer(Y[e, t] - pred, phi[0])
        return float(torch.stack(mse).mean().item())
    tf = train_transformer(Xtr, Ytr, args.seed, args.epochs)
    with torch.no_grad():
        tf_clean = float(((tf(Xte) - Yte) ** 2).mean().item())
        tf_drift = float(((tf(Xdr) - Ydr) ** 2).mean().item())
    ttt_clean = ttt_eval(tf, Xte, Yte, args.ttt_lr, args.ttt_scope)
    ttt_drift = ttt_eval(tf, Xdr, Ydr, args.ttt_lr, args.ttt_scope)
    out = {
        "seed": args.seed, "device": str(device),
        "transformer_clean": tf_clean, "transformer_drift": tf_drift,
        "ttt_clean": ttt_clean, "ttt_drift": ttt_drift,
        "ttt_scope": args.ttt_scope, "ttt_lr": args.ttt_lr,
        "activation_frozen_clean": act_eval(Xte, Yte, Kte, False),
        "activation_online_clean": act_eval(Xte, Yte, Kte, True),
        "activation_frozen_drift": act_eval(Xdr, Ydr, Kdr, False),
        "activation_online_drift": act_eval(Xdr, Ydr, Kdr, True),
    }
    import json
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
