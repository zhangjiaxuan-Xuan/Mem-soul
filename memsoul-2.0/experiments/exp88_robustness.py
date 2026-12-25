"""E88: unified robustness checks: noise/mask, K=4, nonlinear.

Same P1 protocol and model families.  For each condition: base T, EM, hidden
self-supervised gate, per-mode residual, activation-only direct I/O, TTT.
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
from exp65_continual import make_stream_data, stream_metrics, local_stream
from exp73_four_modes import (make_clean as k4_clean, make_stream as k4_stream,
                              train_gate_selfsup as k4_gate, gate_predict as k4_predict,
                              residual_gate, matched_acc, ttt_stream)
from exp75_nonlinear import make_clean as nl_clean, make_stream as nl_stream


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one(condition, seed, args, device):
    T = args.horizon
    if condition in ('noise', 'mask'):
        Xtr, Ytr, _ = make_data(seed + 11, 80, T, 0.05, False)
        X, Y, K, phase = make_stream_data(seed + 33, args.n_clean, args.n_drift, T, 0.05)
        Xtr, Ytr = Xtr.to(device), Ytr.to(device)
        X, Y, K = X.to(device), Y.to(device), K.to(device)
        g = torch.Generator(); g.manual_seed(seed + 999)
        if condition == 'noise':
            X = X.clone()
            X[:, :, :2] = X[:, :, :2] + args.noise * torch.randn(X[:, :, :2].shape, generator=g).to(device)
        else:
            X[:, :, 1] = 0.0
    elif condition == 'k4':
        Xtr, Ytr, _ = k4_clean(seed + 11, 80, T, 0.05, K=4)
        X, Y, K, phase = k4_stream(seed + 33, args.n_clean, args.n_drift, T, 0.05, K=4)
        Xtr, Ytr = Xtr.to(device), Ytr.to(device)
        X, Y, K = X.to(device), Y.to(device), K.to(device)
    elif condition == 'nonlinear':
        Xtr, Ytr, _ = nl_clean(seed + 11, 80, T, 0.05, K=3)
        X, Y, K, phase = nl_stream(seed + 33, args.n_clean, args.n_drift, T, 0.05, K=3)
        Xtr, Ytr = Xtr.to(device), Ytr.to(device)
        X, Y, K = X.to(device), Y.to(device), K.to(device)
    else:
        raise ValueError(condition)

    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(4 if condition == 'k4' else 3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, _ = fit_hmm_em_fast(Xtr, Ytr, K=W0.shape[0], W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); head = k4_gate(base, Xtr, Ytr, W, device); t_gate = time.perf_counter() - t2
    with torch.no_grad(): bp = base(X)
    g_self = k4_predict(head, base, X)
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    t3 = time.perf_counter(); router = GRURouterFast(8, W.shape[0]).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t3
    g_act = router(X)
    rows = {
        'T_only': stream_metrics(bp, Y, K, phase),
        'T_local': stream_metrics(residual_gate(bp, g_self, X, Y, args.eta), Y, K, phase),
        'activation_only': stream_metrics(local_stream(torch.zeros_like(Y), W, router, X, Y, args.eta), Y, K, phase),
    }
    t4 = time.perf_counter(); P = ttt_stream(base, X, Y, args.ttt_lr); t_ttt = time.perf_counter() - t4
    rows['TTT'] = stream_metrics(P, Y, K, phase)
    return {
        'gate_acc_selfsup': matched_acc(g_self, K),
        'gate_acc_activation': matched_acc(g_act, K),
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'gate': t_gate, 'router': t_router, 'ttt': t_ttt},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.1)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--ttt_lr', type=float, default=1e-4)
    p.add_argument('--conditions', nargs='+', default=['noise', 'mask', 'k4', 'nonlinear'])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    out = {'seed': args.seed, 'device': str(device), 'protocol': {'horizon': args.horizon, 'noise': args.noise, 'eta': args.eta, 'ttt_lr': args.ttt_lr}, 'conditions': {}}
    for cond in args.conditions:
        out['conditions'][cond] = run_one(cond, args.seed, args, device)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
