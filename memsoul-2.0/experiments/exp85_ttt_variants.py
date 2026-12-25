"""E85: stronger TTT variants under unified P1 with validation-selected lr.

Variants: full Adam, last-layer (out head), last-block+ln+out, full AdamW.
No test tuning: each variant picks its lr on a separate validation stream.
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

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from exp53_hidden_online import make_data
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nparams_named(m, which):
    return int(sum(p.numel() for n, p in m.named_parameters() if which(n)))


def ttt_subset(base, X, Y, lr, which, weight_decay=0.0):
    m = copy.deepcopy(base)
    params = [p for n, p in m.named_parameters() if which(n)]
    if weight_decay > 0:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(params, lr=lr)
    P = torch.zeros_like(Y)
    for e in range(X.shape[0]):
        for t in range(X.shape[1]):
            pred = m(X[e:e + 1, :t + 1])[0, -1]
            P[e, t] = pred.detach()
            loss = ((pred - Y[e, t]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return P


def which_all(n):
    return True


def which_last(n):
    return n in ('out.weight', 'out.bias')


def which_lastblock(n):
    return n.startswith('blocks.1.') or n in ('ln.weight', 'ln.bias', 'out.weight', 'out.bias')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)

    Xtr, Ytr, _ = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    Xval, Yval, Kval, phval = make_stream_data(args.seed + 77, args.n_clean, args.n_drift, args.horizon, args.noise)
    Xte, Yte, Kte, phte = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, args.horizon, args.noise)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    Xval, Yval, Kval = Xval.to(device), Yval.to(device), Kval.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    t0 = time.perf_counter()
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    t_base = time.perf_counter() - t0

    variants = {
        'full': (which_all, [1e-4, 3e-4], 0.0),
        'last': (which_last, [3e-3, 1e-3, 3e-4, 1e-4], 0.0),
        'lastblock': (which_lastblock, [1e-3, 3e-4, 1e-4], 0.0),
        'full_wd': (which_all, [1e-4, 3e-4], 0.01),
    }
    results = {}
    selected = {}
    times = {}
    for name, (which, lrs, wd) in variants.items():
        val_rows = {}
        for lr in lrs:
            t1 = time.perf_counter()
            P = ttt_subset(base, Xval, Yval, lr, which, wd)
            times[f'{name}_{lr}_val'] = time.perf_counter() - t1
            m = stream_metrics(P, Yval, Kval, phval)
            val_rows[str(lr)] = m
        # select by mean of clean/drift/return
        best_lr = min(lrs, key=lambda lr: sum(val_rows[str(lr)][k] for k in ('clean', 'drift', 'return')) / 3)
        val_mean = sum(val_rows[str(best_lr)][k] for k in ('clean', 'drift', 'return')) / 3
        t1 = time.perf_counter()
        P = ttt_subset(base, Xte, Yte, best_lr, which, wd)
        times[f'{name}_{best_lr}_test'] = time.perf_counter() - t1
        test_m = stream_metrics(P, Yte, Kte, phte)
        results[name] = {
            'best_lr': best_lr,
            'validation_mean': val_mean,
            'validation': val_rows[str(best_lr)],
            'test': test_m,
            'updated_params': nparams_named(base, which),
            'weight_decay': wd,
        }
        selected[name] = val_mean
    overall = min(selected, key=selected.get)
    out = {
        'seed': args.seed,
        'device': str(device),
        'protocol': {'horizon': args.horizon, 'n_clean': args.n_clean, 'n_drift': args.n_drift,
                     'noise': args.noise, 'train_episodes': 80},
        'base_T_params': nparams_named(base, which_all),
        'variants': results,
        'selected_by_validation': overall,
        'stage_times_s': {'base': t_base, **times},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
