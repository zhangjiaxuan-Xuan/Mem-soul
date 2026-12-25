"""E63: TTT learning-rate sweep on the E62 sequential-drift task.

Tests the boundary between fast adaptation and catastrophic forgetting:
full-parameter online TTT at lr in {1e-5, 1e-4, 5e-4, 1e-3}.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--train_episodes', type=int, default=80)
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
    Xph, Yph, Kph = make_seq_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xph, Yph, Kph = Xph.to(device), Yph.to(device), Kph.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    rows = {}
    for lr in args.lrs:
        t = time.perf_counter()
        ttt_pred = ttt_eval(base, Xph, Yph, lr)
        rows[str(lr)] = {'metrics': phase_metrics(ttt_pred, Yph, Kph), 'seconds': time.perf_counter() - t}
    # Reference local/global residuals at eta=0.1 (same base T).
    with torch.no_grad():
        bp = base(Xph)
    preds = eval_residuals_fast(bp, W, router, Xph, Yph, 0.1)
    ref = {name: phase_metrics(P, Yph, Kph) for name, P in preds.items()}
    out = {
        'seed': args.seed, 'device': str(device), 'lrs': args.lrs,
        'base_clean_phase': phase_metrics(bp, Yph, Kph),
        'ttt': rows, 'reference_eta0.1': ref,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
