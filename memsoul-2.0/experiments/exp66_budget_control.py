"""E66: budget-matched shared residual control.

T_local stores K residual matrices (K*2*5=30 params/state per step).
T_shared_quad stores one 2x15 matrix over current features plus all 10
pairwise quadratic terms (30 params/state).  It has the same budget but no
per-mode state and no extra history.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast
from exp53_hidden_online import make_data
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics, residual_stream, local_stream


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def quad_features(phi):
    terms = []
    for i in range(phi.numel()):
        for j in range(i + 1, phi.numel()):
            terms.append((phi[i] * phi[j]).unsqueeze(0))
    return torch.cat([phi, torch.cat(terms)])


def shared_quad_stream(base_pred, X, Y, eta):
    E, T, D = X.shape
    R = torch.zeros(2, 15, device=X.device)
    P = torch.zeros_like(Y)
    for e in range(E):
        for t in range(T):
            feat = quad_features(X[e, t])
            pred = base_pred[e, t] + R @ feat
            P[e, t] = pred
            R = R + eta * torch.outer(Y[e, t] - pred, feat)
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--eta', type=float, default=0.2)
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
    rows['T_shared_quad'] = stream_metrics(shared_quad_stream(bp, X, Y, args.eta), Y, K, phase)
    rows['T_local'] = stream_metrics(residual_stream(bp, W, router, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'base_T_stream_mse': float(((base(X) - Y) ** 2).mean().item()),
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
        'param_counts': {
            'base': sum(p.numel() for p in base.parameters()),
            'T_shared_residual': 10, 'T_shared_quad_residual': 30,
            'T_local_residual': 30,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
