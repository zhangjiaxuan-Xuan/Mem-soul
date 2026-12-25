"""E75: nonlinear hidden-context dynamics generalization.

Mode-specific nonlinear term: x_next = A[k] x + B[k] u + b[k] + 0.25 tanh(C[k] x).
Base T is trained clean; EM linear experts + hidden-state gate + local residual.
"""

from __future__ import annotations

import argparse
import copy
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
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import stream_metrics
from exp73_four_modes import train_gate_selfsup, gate_predict, residual_gate, matched_acc


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def make_dynamics(seed, K=3):
    g = torch.Generator(); g.manual_seed(seed)
    angles = [0.0, 0.75, -0.85][:K]
    A0 = [0.85 * rotation(a) for a in angles]
    B0 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(K)]
    b0 = [torch.randn(2, generator=g) * 0.05 for _ in range(K)]
    C = [torch.randn(2, 2, generator=g) * 0.7 for _ in range(K)]
    A1 = [0.8 * rotation(a + 0.5) for a in angles]
    B1 = [torch.randn(2, 2, generator=g) * 0.15 for _ in range(K)]
    b1 = [torch.randn(2, generator=g) * 0.05 for _ in range(K)]
    return (A0, B0, b0, C), (A1, B1, b1, C)


def step(A, B, b, C, k, x, u):
    return A[k] @ x + B[k] @ u + b[k] + 0.25 * torch.tanh(C[k] @ x)


def make_clean(seed, episodes, horizon, noise, K=3):
    (A0, B0, b0, C0), (A1, B1, b1, C1) = make_dynamics(seed, K)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, Ks = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % K
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            nxt = step(A0, B0, b0, C0, k, x, u) + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k); x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); Ks.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(Ks)


def make_stream(seed, n_clean, n_drift, horizon, noise, K=3):
    (A0, B0, b0, C0), (A1, B1, b1, C1) = make_dynamics(seed, K)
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
            A, B, b, C = (A1, B1, b1, C1) if drift else (A0, B0, b0, C0)
            nxt = step(A, B, b, C, k, x, u) + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k); x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); Ks.append(torch.tensor(ks))
        phase.append('clean' if e < n_clean else ('drift' if drift else 'return'))
    return torch.stack(X), torch.stack(Y), torch.stack(Ks), phase


def ttt_stream(base, X, Y, lr):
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
    T = args.horizon; K = 3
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
