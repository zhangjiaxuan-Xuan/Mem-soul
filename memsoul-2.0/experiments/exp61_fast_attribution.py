"""E61: fast vectorized activation attribution benchmark (GPU/CPU).

Uses fast_activation.py to replace per-episode EM/router loops.  A short
attribution run (E59/E60 design) verifies accuracy and measures throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import (
    fit_hmm_em_fast,
    hmm_filter_targets_fast,
    GRURouterFast,
    train_router_fast,
    eval_residuals_fast,
)
from exp53_hidden_online import TinyTransformer, make_data
from exp59_attribution import make_phase_data, metrics, fit_mode_probe


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_base(X, Y, seed, epochs, device):
    set_seed(seed)
    m = TinyTransformer(X.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((m(X) - Y) ** 2).mean(); loss.backward(); opt.step()
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--train_episodes', type=int, default=80)
    p.add_argument('--eta', type=float, default=0.1)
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
    Xte, Yte, Kte = make_data(args.seed + 22, args.episodes, T, 0.05, False)
    Xph, Yph, Kph = make_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    Xte, Yte = Xte.to(device), Yte.to(device)
    Xph, Yph = Xph.to(device), Yph.to(device)
    Ktr, Kte, Kph = Ktr.to(device), Kte.to(device), Kph.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    with torch.no_grad():
        bp = base(Xph)
    t3 = time.perf_counter(); preds = eval_residuals_fast(bp, W, router, Xph, Yph, args.eta); t_eval = time.perf_counter() - t3
    rows = {k: metrics(P, Yph, Kph, None) for k, P in preds.items()}
    # Use the base mode probe only (row labels included for continuity).
    t4 = time.perf_counter()
    probe = fit_mode_probe(base, Xtr, Ktr, Xte, Kte, device)
    t_probe = time.perf_counter() - t4
    out = {
        'seed': args.seed, 'device': str(device), 'horizon': T,
        'eta': args.eta, 'base_clean_test': float(((base(Xte) - Yte) ** 2).mean().item()),
        'mode_probe_T': probe, 'models': rows,
        'stage_times_s': {'base_training': t_base, 'em': t_em, 'router': t_router, 'eta_eval': t_eval, 'probe': t_probe},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
