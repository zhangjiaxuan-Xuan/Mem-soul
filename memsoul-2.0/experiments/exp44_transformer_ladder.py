"""E44: Transformer co-design ladder on the hidden-context switching task.

Conditions (same data, CPU, 5 seeds):
  standard:  Tiny causal Transformer with standard FFN
  addon:     standard FFN + parallel activation-FFN branch (learned scale)
  coded:     activation-FFN replaces the standard FFN
Reference: oracle-context linear ridge, shared linear ridge, E43 activation core.

The activation-FFN is a per-token gated mixture of nonlinear linear experts;
it is the activation logic as a feature transform.  The recurrent activation
core (E43) is the activation-only reference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class ActivationFFN(nn.Module):
    def __init__(self, d, k_experts=8):
        super().__init__()
        self.k = k_experts
        self.gate = nn.Linear(d, k_experts)
        self.W = nn.Parameter(torch.randn(k_experts, d, d) / math.sqrt(d))

    def forward(self, x):
        g = torch.softmax(self.gate(x), dim=-1)  # (B,T,K)
        e = torch.einsum("btd,kod->btko", x, self.W)
        e = F.gelu(e)
        return (g.unsqueeze(-1) * e).sum(dim=2)


class Block(nn.Module):
    def __init__(self, d, nhead, mode, k_experts=8):
        super().__init__()
        self.mode = mode
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        if mode in ("standard", "addon"):
            self.ffn = nn.Sequential(
                nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
            )
        if mode in ("addon", "coded"):
            self.act = ActivationFFN(d, k_experts)
        if mode == "addon":
            self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        h = self.ln2(x)
        if self.mode == "standard":
            x = x + self.ffn(h)
        elif self.mode == "addon":
            x = x + self.ffn(h) + self.alpha * self.act(h)
        else:
            x = x + self.act(h)
        return x


class TinyTransformer(nn.Module):
    def __init__(self, horizon, d=32, nhead=4, layers=2, mode="standard", k_experts=8):
        super().__init__()
        self.inp = nn.Linear(5, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, nhead, mode, k_experts) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.inp(x) + self.pos[:, :T]
        for block in self.blocks:
            h = block(h, mask)
        return self.out(self.ln(h))


def train_model(mode, Xtr, Ytr, seed, epochs, lr, d, nhead, layers, k_experts):
    set_seed(seed)
    model = TinyTransformer(Xtr.shape[1], d, nhead, layers, mode, k_experts)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(Xtr)
        loss = ((pred - Ytr) ** 2).mean()
        loss.backward(); opt.step()
    return model


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1], device=X.device), X.T @ Y).T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=40)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d_model", type=int, default=32)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--k_experts", type=int, default=8)
    p.add_argument("--ridge", type=float, default=1e-2)
    args = p.parse_args()
    device = torch.device("cpu")
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, args.horizon, 0.05)
    Xte, Yte, Kte = make_data(args.seed + 22, args.test_episodes, args.horizon, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    out = {"seed": args.seed, "device": str(device)}
    # shared / oracle linear references
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    Ws = fit_ridge(Xf, Yf, args.ridge)
    shared_pred = Xte.reshape(-1, 5) @ Ws.T
    out["shared_ridge_mse"] = float(((shared_pred - Yte.reshape(-1, 2)) ** 2).mean().item())
    Wk = [fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge) for k in range(3)]
    oracle_pred = torch.stack([
        Wk[int(Kte[e, t])] @ Xte[e, t] for e in range(Xte.shape[0]) for t in range(Xte.shape[1])
    ]).reshape(Xte.shape[0], Xte.shape[1], 2)
    out["oracle_ridge_mse"] = float(((oracle_pred - Yte) ** 2).mean().item())
    out["persistence_mse"] = float(((Xte[:, :, :2] - Yte) ** 2).mean().item())
    for mode in ["standard", "addon", "coded"]:
        model = train_model(mode, Xtr, Ytr, args.seed, args.epochs, args.lr,
                            args.d_model, args.nhead, args.layers, args.k_experts)
        with torch.no_grad():
            pred = model(Xte)
            mse = ((pred - Yte) ** 2).mean().item()
        out[mode] = {"mse": mse, "params": sum(p.numel() for p in model.parameters())}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
