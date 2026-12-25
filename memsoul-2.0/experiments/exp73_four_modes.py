"""E73: generalization to 4 latent modes (fast GPU pipeline).

Same hidden-context continuous stream task, but K=4 modes and all-mode drift.
Tests whether the hidden-state self-supervised gate + local residual result
survives a larger latent space.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import TinyTransformer
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import stream_metrics


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def make_dynamics(seed, K=4):
    g = torch.Generator(); g.manual_seed(seed)
    angles = [0.0, 0.45, -0.7, 0.95][:K]
    A0 = [0.9 * rotation(a) for a in angles]
    B0 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(K)]
    b0 = [torch.randn(2, generator=g) * 0.05 for _ in range(K)]
    A1 = [0.85 * rotation(a + 0.5) for a in angles]
    B1 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(K)]
    b1 = [torch.randn(2, generator=g) * 0.05 for _ in range(K)]
    return (A0, B0, b0), (A1, B1, b1)


def make_clean(seed, episodes, horizon, noise, K=4):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, K)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, Ks = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % K
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            nxt = A0[k] @ x + B0[k] @ u + b0[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k); x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); Ks.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(Ks)


def make_stream(seed, n_clean, n_drift, horizon, noise, K=4):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, K)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, Ks, phase = [], [], [], []
    for e in range(n_clean + n_drift + n_clean):
        drift = n_clean <= e < n_clean + n_drift
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % K
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            A, B, b = (A1, B1, b1) if drift else (A0, B0, b0)
            nxt = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k); x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); Ks.append(torch.tensor(ks))
        phase.append('clean' if e < n_clean else ('drift' if drift else 'return'))
    return torch.stack(X), torch.stack(Y), torch.stack(Ks), phase


def train_gate_selfsup(base, X, Y, W, device, epochs=500):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
    H = H.reshape(-1, H.shape[-1]); Xf = X.reshape(-1, 5); Yf = Y.reshape(-1, 2)
    head = nn.Linear(H.shape[1], W.shape[0]).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    expert = torch.einsum("nd,kod->nko", Xf, W)
    for _ in range(epochs):
        g = F.softmax(head(H), dim=-1)
        pred = (g.unsqueeze(-1) * expert).sum(1)
        loss = ((pred - Yf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return head


def gate_predict(head, base, X):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
        return torch.softmax(head(H), dim=-1)


def residual_gate(base_pred, gates, X, Y, eta):
    E, T, _ = X.shape; K = gates.shape[-1]
    R = torch.zeros(K, 2, 5, device=X.device)
    P = torch.zeros_like(Y)
    for e in range(E):
        for t in range(T):
            phi = X[e, t]; g = gates[e, t]
            pred = sum(g[k] * (R[k] @ phi) for k in range(K))
            P[e, t] = base_pred[e, t] + pred
            err = Y[e, t] - P[e, t]
            R = R + eta * g[:, None, None] * err[None, :, None] * phi[None, None, :]
    return P


def matched_acc(gates, Kt):
    K = int(Kt.max().item()) + 1
    conf = torch.zeros(K, K, device=Kt.device)
    a = gates.argmax(-1)
    for i in range(K):
        for j in range(K):
            conf[i, j] = ((Kt == i) & (a == j)).float().sum()
    best = max(itertools.permutations(range(K)), key=lambda p: sum(conf[i, p[i]].item() for i in range(K)))
    return sum(conf[i, best[i]].item() for i in range(K)) / conf.sum().item()


def ttt_stream(base, X, Y, lr):
    import copy
    m = copy.deepcopy(base); opt = torch.optim.Adam(m.parameters(), lr=lr)
    P = torch.zeros_like(Y)
    for e in range(X.shape[0]):
        for t in range(X.shape[1]):
            pred = m(X[e:e+1, :t+1])[0, -1]
            P[e, t] = pred.detach()
            loss = ((pred - Y[e, t]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--ttt_lrs', nargs='+', type=float, default=[1e-4, 1e-3])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon; K = 4
    Xtr, Ytr, Ktr = make_clean(args.seed + 11, 80, T, 0.05, K)
    X, Y, Ks, phase = make_stream(args.seed + 33, args.n_clean, args.n_drift, T, 0.05, K)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    X, Y, Ks = X.to(device), Y.to(device), Ks.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=K)
    head = train_gate_selfsup(base, Xtr, Ytr, W_em, device)
    gates = gate_predict(head, base, X)
    with torch.no_grad():
        bp = base(X)
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, Ks, phase)
    rows['T_local_selfsup'] = stream_metrics(residual_gate(bp, gates, X, Y, args.eta), Y, Ks, phase)
    for lr in args.ttt_lrs:
        rows[f'TTT_{lr}'] = stream_metrics(ttt_stream(base, X, Y, lr), Y, Ks, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'gate_selfsup_acc': matched_acc(gates, Ks),
        'models': rows,
        'stage_times_s': {'base': t_base},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
