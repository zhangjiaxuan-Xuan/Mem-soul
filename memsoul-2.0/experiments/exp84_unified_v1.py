"""E84: unified P1 benchmark for activation-only, T-only, T+residual, TTT.

P1: hidden-context 3-mode switching linear dynamics, horizon=120,
80 clean training episodes, 30-episode test stream (10 clean / 10 drift / 10 return).
All models share the same training/test split and 5 seeds.
"""

from __future__ import annotations

import argparse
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
from exp65_continual import make_stream_data, stream_metrics, residual_stream, local_stream, ttt_stream
from exp67_oracle_gate import residual_with_gates
from exp69_thidden_nolabel import matched_accuracy
from exp70_selfsup_gate import train_head_selfsup, gate_predict


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nparams(module):
    return int(sum(p.numel() for p in module.parameters()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--ttt_lrs', nargs='+', type=float, default=[1e-4, 1e-3])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)

    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    X, Y, K, phase = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, args.horizon, args.noise)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    X, Y, K = X.to(device), Y.to(device), K.to(device)

    t0 = time.perf_counter()
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter()
    W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0)
    t_em = time.perf_counter() - t1
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    t2 = time.perf_counter()
    router = GRURouterFast(8, 3).to(device)
    train_router_fast(W, Xtr, Ytr, targets, router)
    t_router = time.perf_counter() - t2
    t3 = time.perf_counter()
    head_self = train_head_selfsup(base, Xtr, Ytr, W, device)
    t_head = time.perf_counter() - t3

    with torch.no_grad():
        bp = base(X)
    g_self = gate_predict(head_self, base, X)
    g_act = router(X)
    g_oracle = F.one_hot(K.long(), 3).float()

    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_shared'] = stream_metrics(residual_with_gates(bp, g_self, X, Y, args.eta, local=False), Y, K, phase)
    rows['T_local_selfsup'] = stream_metrics(residual_with_gates(bp, g_self, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_oracle'] = stream_metrics(residual_with_gates(bp, g_oracle, X, Y, args.eta, local=True), Y, K, phase)
    # activation-only: no base T, direct W_k @ phi + GRU gate.
    rows['activation_only'] = stream_metrics(local_stream(torch.zeros_like(Y), W, router, X, Y, args.eta), Y, K, phase)
    # TTT baselines.
    ttt = {}
    stage = {}
    for lr in args.ttt_lrs:
        t4 = time.perf_counter()
        P = ttt_stream(base, X, Y, lr)
        stage[str(lr)] = time.perf_counter() - t4
        ttt[str(lr)] = stream_metrics(P, Y, K, phase)

    out = {
        'seed': args.seed,
        'device': str(device),
        'protocol': {'horizon': args.horizon, 'n_clean': args.n_clean, 'n_drift': args.n_drift,
                     'noise': args.noise, 'eta': args.eta, 'train_episodes': 80},
        'gate_acc': {
            'T_local_selfsup': matched_accuracy(g_self, K),
            'activation_only': matched_accuracy(g_act, K),
        },
        'models': rows,
        'ttt': ttt,
        'budgets': {
            'base_T_params': nparams(base),
            'hidden_head_params': nparams(head_self),
            'em_expert_params': int(W.numel()),
            'per_mode_residual_params': 30,
            'T_local_params': nparams(base) + nparams(head_self) + 30,
            'T_shared_params': nparams(base) + 10,
            'activation_only_params': int(W.numel()) + nparams(router),
            'activation_only_router_params': nparams(router),
            'T_local_state': 30,
            'T_shared_state': 10,
            'activation_only_state': int(W.numel()),
            'ttt_params': nparams(base),
            'ttt_updated_params': nparams(base),
        },
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router, 'hidden_head': t_head, 'ttt': stage},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
