"""E65: cross-episode continual adaptation / catastrophic forgetting.

A stream of 30 episodes: 10 clean, 10 all-mode drift, 10 clean return.
State (TTT weights or activation residuals) persists across episodes; unlike
E62/E63 there is no reset between episodes.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast
from exp53_hidden_online import make_data, make_dynamics
from exp62_forgetting import train_base


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_stream_data(seed, n_clean, n_drift, horizon, noise):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, K, phase = [], [], [], []
    for e in range(n_clean + n_drift + n_clean):
        drift = n_clean <= e < n_clean + n_drift
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % 3
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            A, B, b = (A1, B1, b1) if drift else (A0, B0, b0)
            nxt = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k)
            x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
        phase.append('clean' if e < n_clean else ('drift' if drift else 'return'))
    return torch.stack(X), torch.stack(Y), torch.stack(K), phase


def stream_metrics(P, Y, K, phase):
    out = {}
    Kmodes = int(K.max().item()) + 1
    for name in ['clean', 'drift', 'return']:
        idx = [i for i, p in enumerate(phase) if p == name]
        s = P[idx]
        out[name] = float(((s - Y[idx]) ** 2).mean().item())
        for m in range(Kmodes):
            mask = (K[idx] == m)
            out[f'{name}_mode{m}'] = float(((s[mask] - Y[idx][mask]) ** 2).mean().item())
    return out


def residual_stream(base_pred, W, router, X, Y, eta, local=True):
    """Residual state persists across episodes."""
    E, T, _ = X.shape
    K = W.shape[0]
    device = X.device
    if local:
        R = torch.zeros(K, 2, 5, device=device)
    else:
        R = torch.zeros(2, 5, device=device)
    Wl = W.detach().clone()
    P = torch.zeros_like(Y)
    for e in range(E):
        gates = router(X[e:e+1])[0].detach()  # T,K
        for t in range(T):
            phi = X[e, t]; g = gates[t]
            if local:
                pred = sum(g[k] * (R[k] @ phi) for k in range(K))
            else:
                pred = R @ phi
            P[e, t] = base_pred[e, t] + pred
            err = Y[e, t] - P[e, t]
            if local:
                R = R + eta * g[:, None, None] * err[None, :, None] * phi[None, None, :]
            else:
                R = R + eta * torch.outer(err, phi)
        # reset router per episode is implicit; residual persists
    return P


def local_stream(base_pred, W, router, X, Y, eta):
    E, T, _ = X.shape; K = W.shape[0]
    Wl = W.detach().clone()
    P = torch.zeros_like(Y)
    for e in range(E):
        gates = router(X[e:e+1])[0].detach()
        for t in range(T):
            g = gates[t]; phi = X[e, t]
            pred = sum(g[k] * (Wl[k] @ phi) for k in range(K))
            P[e, t] = pred
            err = Y[e, t] - pred
            Wl = Wl + eta * g[:, None, None] * err[None, :, None] * phi[None, None, :]
    return P


def ttt_stream(base, X, Y, lr):
    m = copy.deepcopy(base)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    P = torch.zeros_like(Y)
    for e in range(X.shape[0]):
        for t in range(X.shape[1]):
            pred = m(X[e:e+1, :t + 1])[0, -1]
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
    T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, T, 0.05, False)
    X, Y, K, phase = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, T, 0.05)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    X, Y, K = X.to(device), Y.to(device), K.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    with torch.no_grad():
        bp = base(X)
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_shared'] = stream_metrics(residual_stream(bp, W, router, X, Y, args.eta, local=False), Y, K, phase)
    rows['T_local'] = stream_metrics(residual_stream(bp, W, router, X, Y, args.eta, local=True), Y, K, phase)
    rows['local_only'] = stream_metrics(local_stream(bp, W, router, X, Y, args.eta), Y, K, phase)
    ttt = {}
    for lr in args.ttt_lrs:
        P = ttt_stream(base, X, Y, lr)
        ttt[str(lr)] = stream_metrics(P, Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'n_clean': args.n_clean, 'n_drift': args.n_drift, 'horizon': T,
        'models': rows, 'ttt': ttt,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
