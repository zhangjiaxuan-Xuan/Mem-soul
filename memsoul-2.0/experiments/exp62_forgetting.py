"""E62: stronger sequential drift/forgetting test (fast GPU pipeline).

Phases (horizon 120):
  0:30   clean
  30:60  mode 0 drifts to A1,B1
  60:90  mode 1 drifts to A1,B1 (mode 0 clean again)
  90:120 all modes clean (return)

Compares frozen T, T+shared residual, T+local residual, local-only, and full TTT.
Uses the vectorized fast_activation pipeline.
"""

from __future__ import annotations

import argparse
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

from fast_activation import (
    fit_hmm_em_fast,
    hmm_filter_targets_fast,
    GRURouterFast,
    train_router_fast,
    eval_residuals_fast,
)
from exp53_hidden_online import TinyTransformer, make_data, make_dynamics
from exp59_attribution import fit_mode_probe
from exp60_attribution_ext import ttt_eval


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_seq_phase_data(seed, episodes, horizon, noise):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, K = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % 3
            u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            drift = (k == 0 and 30 <= t < 60) or (k == 1 and 60 <= t < 90)
            A, B, b = (A1, B1, b1) if drift else (A0, B0, b0)
            nxt = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k)
            x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(K)


def phase_metrics(P, Y, K):
    # intervals and label
    phases = [(0, 30, 'clean0'), (30, 60, 'drift_mode0'), (60, 90, 'drift_mode1'), (90, 120, 'return')]
    sq = (P - Y) ** 2
    out = {}
    for t0, t1, name in phases:
        s = sq[:, t0:t1]
        out[name] = float(s.mean().item())
        for m in range(3):
            out[f'{name}_mode{m}'] = float(s[K[:, t0:t1] == m].mean().item())
    return out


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
    p.add_argument('--ttt_lr', type=float, default=1e-4)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device) if args.device != 'auto' else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, T, 0.05, False)
    Xte, Yte, Kte = make_data(args.seed + 22, args.episodes, T, 0.05, False)
    Xph, Yph, Kph = make_seq_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    Xph, Yph, Kph = Xph.to(device), Yph.to(device), Kph.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    with torch.no_grad():
        bp = base(Xph)
    t3 = time.perf_counter(); preds = eval_residuals_fast(bp, W, router, Xph, Yph, args.eta); t_eval = time.perf_counter() - t3
    rows = {name: phase_metrics(P, Yph, Kph) for name, P in preds.items()}
    t4 = time.perf_counter(); ttt_pred = ttt_eval(base, Xph, Yph, args.ttt_lr); t_ttt = time.perf_counter() - t4
    ttt_rows = phase_metrics(ttt_pred, Yph, Kph)
    t5 = time.perf_counter(); probe = fit_mode_probe(base, Xtr, Ktr, Xte, Kte, device); t_probe = time.perf_counter() - t5
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta, 'ttt_lr': args.ttt_lr,
        'base_clean_test': float(((base(Xte) - Yte) ** 2).mean().item()),
        'mode_probe_T': probe, 'models': rows, 'ttt': ttt_rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router, 'eval': t_eval, 'ttt': t_ttt, 'probe': t_probe},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
