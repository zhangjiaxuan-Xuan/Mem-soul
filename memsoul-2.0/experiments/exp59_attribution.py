"""E59: attribution / retention test for base Transformer + activation local memory.

Hidden-context switching task, horizon 120, partial drift of mode 0:
  phase 0 (0:40)   clean dynamics
  phase 1 (40:80)  mode 0 uses drifted dynamics; modes 1/2 stay clean
  phase 2 (80:120) return to clean

Base Transformer is trained clean and frozen.  Activation residual experts are
per-mode (local) or shared, initialized at zero, and updated online from the
observed next state.  We measure clean/drift/return performance, unaffected-mode
retention, and a linear mode probe on Transformer hidden states.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))

from exp53_hidden_online import (
    GRURouter,
    TinyTransformer,
    make_dynamics,
    make_data,
    fit_ridge,
    weighted_ridge,
    hmm_filter_targets,
    train_router,
    train_transformer,
)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_phase_data(seed, episodes, horizon, noise):
    """Mode-0 drift in [40,80); all modes clean after 80 (return)."""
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
            use_drift = (k == 0) and (40 <= t < 80)
            A, B, b = (A1, B1, b1) if use_drift else (A0, B0, b0)
            nxt = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k)
            x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); K.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(K)


def transformer_hidden(model, X):
    T = X.shape[1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), diagonal=1)
    h = model.inp(X) + model.pos[:, :T]
    for block in model.blocks:
        h = block(h, mask)
    return model.ln(h), model.out(model.ln(h))


def fit_mode_probe(model, Xtr, Ktr, Xte, Kte, device):
    """Linear probe from Transformer hidden states to the true hidden mode."""
    with torch.no_grad():
        Htr, _ = transformer_hidden(model, Xtr)
        Hte, _ = transformer_hidden(model, Xte)
    Htr = Htr.reshape(-1, Htr.shape[-1]); ytr = Ktr.reshape(-1)
    Hte = Hte.reshape(-1, Hte.shape[-1]); yte = Kte.reshape(-1)
    head = nn.Linear(Htr.shape[1], 3).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad(); loss = F.cross_entropy(head(Htr), ytr); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (head(Hte).argmax(1) == yte).float().mean().item()
    return acc


def metrics(pred, Y, K, phase):
    """MSE by phase and by affected/unaffected mode."""
    T = Y.shape[1]
    rows = {}
    all_sq = ((pred - Y) ** 2)
    def m(sel):
        return float(all_sq[sel].mean().item()) if sel.any() else float('nan')
    rows['all'] = m(torch.ones_like(Y[:, :, 0], dtype=torch.bool))
    rows['clean'] = m(torch.arange(T)[None, :] < 40) if False else float(all_sq[:, :40].mean().item())
    rows['drift'] = float(all_sq[:, 40:80].mean().item())
    rows['return'] = float(all_sq[:, 80:].mean().item())
    def phase_mode(t0, t1, mode_cond):
        sel = torch.zeros_like(Y[:, :, 0], dtype=torch.bool)
        sel[:, t0:t1] = mode_cond[:, t0:t1]
        return m(sel)
    rows['drift_mode0'] = phase_mode(40, 80, (K == 0))
    rows['drift_other'] = phase_mode(40, 80, (K != 0))
    rows['return_mode0'] = phase_mode(80, 120, (K == 0))
    rows['return_other'] = phase_mode(80, 120, (K != 0))
    return rows


def eval_with_predictions(base_pred, W, router, X, Y, K, eta=0.05):
    """Return per-model prediction tensors for all four models."""
    Kmodes = len(W)
    preds = {}
    def run(kind):
        P = torch.zeros_like(Y)
        for e in range(X.shape[0]):
            h = torch.zeros(router.cell.hidden_size, device=X.device)
            if kind == 'local_only':
                Wl = [w.clone() for w in W]
            elif kind == 'shared':
                R = torch.zeros(2, 5, device=X.device)
            elif kind == 'local':
                R = [torch.zeros(2, 5, device=X.device) for _ in range(Kmodes)]
            for t in range(X.shape[1]):
                h, g = router(X[e, t], h)
                phi = X[e, t]
                if kind == 'base':
                    pred = base_pred[e, t]
                elif kind == 'local_only':
                    pred = sum(g[k] * (Wl[k] @ phi) for k in range(Kmodes))
                elif kind == 'shared':
                    pred = base_pred[e, t] + R @ phi
                else:
                    pred = base_pred[e, t] + sum(g[k] * (R[k] @ phi) for k in range(Kmodes))
                P[e, t] = pred
                err = Y[e, t] - pred
                if kind == 'local_only':
                    for k in range(Kmodes):
                        Wl[k] = Wl[k] + eta * g[k] * torch.outer(err, phi)
                elif kind == 'shared':
                    R = R + eta * torch.outer(err, phi)
                elif kind == 'local':
                    for k in range(Kmodes):
                        R[k] = R[k] + eta * g[k] * torch.outer(err, phi)
        return P
    preds['T_only'] = run('base')
    preds['T_shared'] = run('shared')
    preds['T_local'] = run('local')
    preds['local_only'] = run('local_only')
    return preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--eta', type=float, default=0.05)
    p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--train_episodes', type=int, default=80)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cpu')
    T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, args.train_episodes, T, 0.05, drift=False)
    Xte, Yte, Kte = make_data(args.seed + 22, args.episodes, T, 0.05, drift=False)
    Xph, Yph, Kph = make_phase_data(args.seed + 33, args.episodes, T, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    Xte, Yte, Kte = Xte.to(device), Yte.to(device), Kte.to(device)
    Xph, Yph, Kph = Xph.to(device), Yph.to(device), Kph.to(device)
    # Base Transformer: trained clean, frozen.
    t_start = time.perf_counter()
    base = train_transformer(Xtr, Ytr, args.seed, args.epochs)
    t_base = time.perf_counter() - t_start
    # Activation experts + router: clean HMM-EM + causal filter teacher.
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
    t_em_start = time.perf_counter()
    with torch.no_grad():
        targets = hmm_filter_targets(Xtr, Ytr, W, 200.0, 0.8)
    router = GRURouter(8, K).to(device)
    train_router(W, Xtr, Ytr, targets, router)
    t_activation = time.perf_counter() - t_em_start
    t_eval_start = time.perf_counter()
    # Base predictions for phase stream (frozen, no residual).
    with torch.no_grad():
        base_ph = base(Xph)
        base_clean = base(Xte)
    preds_ph = eval_with_predictions(base_ph, W, router, Xph, Yph, Kph, args.eta)
    preds_clean = eval_with_predictions(base_clean, W, router, Xte, Yte, Kte, args.eta)
    rows = {}
    for name, P in preds_ph.items():
        rows[name] = metrics(P, Yph, Kph, None)
        rows[name]['clean_test'] = float(((preds_clean[name] - Yte) ** 2).mean().item())
    # Probes: does the Transformer hidden state encode the true mode?
    base_probe = fit_mode_probe(base, Xtr, Ktr, Xte, Kte, device)
    set_seed(args.seed + 777)
    rand_t = TinyTransformer(T).to(device)
    rand_probe = fit_mode_probe(rand_t, Xtr, Ktr, Xte, Kte, device)
    with torch.no_grad():
        rand_base = rand_t(Xph)
    rand_preds = eval_with_predictions(rand_base, W, router, Xph, Yph, Kph, args.eta)
    rand_rows = {name: metrics(P, Yph, Kph, None) for name, P in rand_preds.items()}
    t_eval = time.perf_counter() - t_eval_start
    out = {
        'seed': args.seed, 'device': str(device), 'horizon': T,
        'episodes': args.episodes,
        'base_T_clean_test': float(((base_clean - Yte) ** 2).mean().item()),
        'random_T_clean_test': float(((rand_t(Xte) - Yte) ** 2).mean().item()),
        'mode_probe_T': base_probe, 'mode_probe_random_T': rand_probe,
        'stage_times_s': {'base_training': t_base, 'activation_router': t_activation, 'evaluation_and_probe': t_eval},
        'models': rows, 'random_T_models': rand_rows,
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
