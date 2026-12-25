"""E64: validation-selected eta and TTT lr for the E62 sequential-drift task.

Train base T/EM/router on clean train; select eta (T_shared/T_local/local_only)
and TTT lr on a separate validation phase stream; evaluate held-out test once.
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

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast, eval_residuals_fast
from exp53_hidden_online import make_data
from exp60_attribution_ext import ttt_eval
from exp62_forgetting import make_seq_phase_data, phase_metrics, train_base


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def score(metrics):
    return 0.25 * (metrics['clean0'] + metrics['drift_mode0'] + metrics['drift_mode1'] + metrics['return'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--train_episodes', type=int, default=80)
    p.add_argument('--etas', nargs='+', type=float, default=[0.005, 0.02, 0.05, 0.1, 0.2])
    p.add_argument('--lrs', nargs='+', type=float, default=[1e-5, 1e-4, 5e-4, 1e-3])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, T, 0.05, False)
    Xva, Yva, Kva = make_seq_phase_data(args.seed + 66, args.episodes, T, 0.05)
    Xte, Yte, Kte = make_seq_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    Xva, Yva = Xva.to(device), Yva.to(device)
    Xte, Yte = Xte.to(device), Yte.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    with torch.no_grad():
        bp_va = base(Xva); bp_te = base(Xte)
    # eta selection on validation
    val_rows = {}
    for eta in args.etas:
        P = eval_residuals_fast(bp_va, W, router, Xva, Yva, eta)
        val_rows[str(eta)] = {name: phase_metrics(Pmod, Yva, Kva) for name, Pmod in P.items()}
    selected_eta = {}
    for model in ['T_shared', 'T_local', 'local_only']:
        selected_eta[model] = min(args.etas, key=lambda eta: score(val_rows[str(eta)][model]))
    # test at selected eta
    test_rows = {name: phase_metrics(P, Yte, Kte) for name, P in eval_residuals_fast(bp_te, W, router, Xte, Yte, 0.1).items()}
    for model, eta in selected_eta.items():
        P = eval_residuals_fast(bp_te, W, router, Xte, Yte, eta)
        test_rows[model] = phase_metrics(P[model], Yte, Kte)
    # TTT lr selection on validation
    ttt_val = {}
    for lr in args.lrs:
        P = ttt_eval(base, Xva, Yva, lr)
        ttt_val[str(lr)] = {'metrics': phase_metrics(P, Yva, Kva), 'seconds': None}
    selected_lr = min(args.lrs, key=lambda lr: score(ttt_val[str(lr)]['metrics']))
    P = ttt_eval(base, Xte, Yte, selected_lr)
    ttt_test = phase_metrics(P, Yte, Kte)
    out = {
        'seed': args.seed, 'device': str(device),
        'etas': args.etas, 'lrs': args.lrs,
        'val_models': val_rows,
        'selected_eta': selected_eta,
        'test_models': test_rows,
        'ttt_validation': ttt_val,
        'selected_ttt_lr': selected_lr,
        'ttt_test': ttt_test,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
