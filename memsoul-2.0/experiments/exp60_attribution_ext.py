"""E60: E59 extension with eta sweep and full-TTT forgetting baseline.

Base Transformer + activation residual attribution on the hidden-context
phase task; tests whether local residual only wins at a different step size,
and whether full online fine-tuning (TTT) adapts but forgets.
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

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))

from exp53_hidden_online import (
    GRURouter,
    TinyTransformer,
    make_data,
    weighted_ridge,
    hmm_filter_targets,
    train_router,
    train_transformer,
)
from exp59_attribution import (
    make_phase_data,
    metrics,
    eval_with_predictions,
    fit_mode_probe,
)


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ttt_eval(base, X, Y, lr=1e-4):
    """Full-parameter online TTT on the phase stream (causal, one step/update)."""
    P = torch.zeros_like(Y)
    for e in range(X.shape[0]):
        m = copy.deepcopy(base)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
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
    p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--train_episodes', type=int, default=80)
    p.add_argument('--etas', nargs='+', type=float, default=[0.005, 0.02, 0.05, 0.1])
    p.add_argument('--ttt_lr', type=float, default=1e-4)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    set_seed(args.seed); torch.set_num_threads(args.threads)
    device = torch.device('cpu'); T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, T, 0.05, drift=False)
    Xte, Yte, Kte = make_data(args.seed + 22, args.episodes, T, 0.05, drift=False)
    Xph, Yph, Kph = make_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    Xph, Yph, Kph = Xph.to(device), Yph.to(device), Kph.to(device)
    t0 = time.perf_counter()
    base = train_transformer(Xtr, Ytr, args.seed, args.epochs)
    t_base = time.perf_counter() - t0
    K = 3; Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    W = [nn.Parameter(torch.randn(2, 5, device=device) * 0.3) for _ in range(K)]
    for _ in range(20):
        with torch.no_grad():
            Tmat = torch.full((K, K), 0.1, device=device); Tmat.fill_diagonal_(0.8)
            logT = torch.log(Tmat + 1e-8)
            post = torch.zeros(args.train_episodes, T, K, device=device)
            for e in range(args.train_episodes):
                errs = torch.stack([((Ytr[e] - Xtr[e] @ W[k].T) ** 2).mean(1) for k in range(K)], dim=1)
                emit = -200.0 * errs
                alpha = torch.zeros(T, K, device=device); beta = torch.zeros(T, K, device=device)
                alpha[0] = emit[0] - math.log(K)
                for t in range(1, T):
                    alpha[t] = emit[t] + torch.logsumexp(alpha[t - 1][:, None] + logT, dim=0)
                for t in range(T - 2, -1, -1):
                    beta[t] = torch.logsumexp(logT + emit[t + 1][None, :] + beta[t + 1][None, :], dim=1)
                post[e] = torch.softmax(alpha + beta, dim=1)
            w = post.reshape(-1, K)
            for k in range(K):
                W[k].copy_(weighted_ridge(Xf, Yf, w[:, k], 1e-2))
    t1 = time.perf_counter()
    with torch.no_grad():
        targets = hmm_filter_targets(Xtr, Ytr, W, 200.0, 0.8)
    router = GRURouter(8, K).to(device)
    train_router(W, Xtr, Ytr, targets, router)
    t_activation = time.perf_counter() - t1
    with torch.no_grad():
        base_ph = base(Xph); base_clean = base(Xte)
    eta_rows = {}
    for eta in args.etas:
        preds_ph = eval_with_predictions(base_ph, W, router, Xph, Yph, Kph, eta)
        preds_clean = eval_with_predictions(base_clean, W, router, Xte, Yte, Kte, eta)
        rows = {}
        for name, P in preds_ph.items():
            rows[name] = metrics(P, Yph, Kph, None)
            rows[name]['clean_test'] = float(((preds_clean[name] - Yte) ** 2).mean().item())
        eta_rows[str(eta)] = rows
    t2 = time.perf_counter()
    ttt_pred = ttt_eval(base, Xph, Yph, args.ttt_lr)
    ttt_rows = metrics(ttt_pred, Yph, Kph, None)
    t_ttt = time.perf_counter() - t2
    base_probe = fit_mode_probe(base, Xtr, Ktr, Xte, Kte, device)
    out = {
        'seed': args.seed, 'device': str(device), 'horizon': T,
        'episodes': args.episodes, 'etas': args.etas,
        'base_T_clean_test': float(((base_clean - Yte) ** 2).mean().item()),
        'mode_probe_T': base_probe,
        'eta_rows': eta_rows, 'ttt': ttt_rows,
        'stage_times_s': {'base_training': t_base, 'activation_router': t_activation, 'eta_eval': t2 - t1, 'ttt': t_ttt},
        'ttt_lr': args.ttt_lr,
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
