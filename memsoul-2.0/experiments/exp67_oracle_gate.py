"""E67: router-gate quality / oracle gate diagnostic.

On the E65 cross-episode stream, compare T_local with the learned router gate
against T_local with a true-mode gate (oracle), and a shared residual.  The
true-mode gate is diagnostic only (not deployable in hidden context).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast
from exp53_hidden_online import make_data
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics, residual_stream


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def residual_with_gates(base_pred, gates, X, Y, eta, local=True):
    E, T, _ = X.shape
    K = 3
    R = torch.zeros(K, 2, 5, device=X.device) if local else torch.zeros(2, 5, device=X.device)
    P = torch.zeros_like(Y)
    for e in range(E):
        for t in range(T):
            phi = X[e, t]; g = gates[e, t]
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
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    X, Y, K = X.to(device), Y.to(device), K.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    # Find the permutation from true mode labels to router labels on clean training data.
    with torch.no_grad():
        gtr = router(Xtr).argmax(-1)
        conf = torch.zeros(3, 3, device=device)
        for k in range(3):
            for j in range(3):
                conf[k, j] = ((Ktr == k) & (gtr == j)).float().sum()
    best_perm = max(itertools.permutations(range(3)), key=lambda p: sum(conf[k, p[k]].item() for k in range(3)))
    perm = torch.tensor(best_perm, device=device)
    train_acc = sum(conf[k, perm[k]].item() for k in range(3)) / conf.sum().item()
    with torch.no_grad():
        gr = router(X).argmax(-1)
        test_acc = (gr == perm[K]).float().mean().item()
        bp = base(X)
    gates = router(X).detach()
    gate_oracle = F.one_hot(perm[K].long(), 3).float()
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_shared'] = stream_metrics(residual_with_gates(bp, gates, X, Y, args.eta, local=False), Y, K, phase)
    rows['T_local_router'] = stream_metrics(residual_with_gates(bp, gates, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_oracle'] = stream_metrics(residual_with_gates(bp, gate_oracle, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'router_perm': list(best_perm),
        'router_train_matched_acc': train_acc,
        'router_test_matched_acc': test_acc,
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
