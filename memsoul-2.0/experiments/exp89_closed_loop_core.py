"""E89: unified closed-loop core comparison under E77 settings.

Hidden-context 3-mode control, horizon=40, random-action clean train, drift at
half, 32 candidate actions.  Compare T_only, T_local, activation-only, TTT,
oracle.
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
from exp53_hidden_online import make_data, make_dynamics
from exp62_forgetting import train_base
from exp69_thidden_nolabel import matched_accuracy
from exp70_selfsup_gate import train_head_selfsup
from exp77_closed_loop import evaluate_episode, oracle_episode
from exp78_closed_ttt import ttt_episode


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def activation_only_episode(W, router, A0, B0, b0, A1, B1, b1, seed, horizon, noise, eta, candidates):
    device = next(router.parameters()).device
    g = torch.Generator(); g.manual_seed(seed)
    x = (torch.randn(2, generator=g) * 0.5).to(device)
    history = torch.zeros(0, 5, device=device)
    Wl = W.detach().clone()
    pre, post, energy, final = [], [], [], []
    half = horizon // 2
    for t in range(horizon):
        k = (t // 5) % 3
        cand = torch.randn(candidates, 2, generator=g).clamp(-2, 2).to(device)
        cand[0] = 0.0
        M = cand.shape[0]
        phi = torch.cat([x.expand(M, 2), cand, torch.ones(M, 1, device=device)], dim=1)
        prefix = phi.unsqueeze(1) if len(history) == 0 else torch.cat(
            [history.unsqueeze(0).expand(M, -1, -1), phi.unsqueeze(1)], dim=1
        )
        with torch.no_grad():
            gates = router(prefix)[:, -1]
            pred = torch.einsum('mk,kod,md->mo', gates, Wl, phi)
        idx = int((pred.pow(2).sum(-1) + 0.01 * cand.pow(2).sum(-1)).argmin().item())
        u = cand[idx]
        A, B, b = (A0, B0, b0) if t < half else (A1, B1, b1)
        y = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g).to(device)
        (pre if t < half else post).append(y.pow(2).sum())
        energy.append(u.pow(2).sum())
        if t == horizon - 1:
            final.append(y.pow(2).sum())
        phi_actual = torch.cat([x, u, torch.ones(1, device=device)])
        g_actual = gates[idx]
        err = y - pred[idx]
        Wl = Wl + eta * g_actual[:, None, None] * err[None, :, None] * phi_actual[None, None, :]
        history = torch.cat([history, phi_actual.unsqueeze(0)], dim=0)
        x = y
    return {
        'pre_state_cost': float(torch.stack(pre).mean().item()),
        'post_state_cost': float(torch.stack(post).mean().item()),
        'final_state_cost': float(torch.stack(final).mean().item()),
        'action_energy': float(torch.stack(energy).mean().item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=40)
    p.add_argument('--test_episodes', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--ttt_lr', type=float, default=1e-4)
    p.add_argument('--candidates', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon
    Xtr, Ytr, _ = make_data(args.seed + 11, 80, T, args.noise, False)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    W, _ = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0)
    head = train_head_selfsup(base, Xtr, Ytr, W, device)
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    rows = {n: [] for n in ['T_only', 'T_local', 'activation_only', 'TTT', 'oracle']}
    for e in range(args.test_episodes):
        seed = args.seed + 1000 + e
        rows['T_only'].append(evaluate_episode(base, head, W, A0, B0, b0, A1, B1, b1, seed, T, args.noise, args.eta, args.candidates, False))
        rows['T_local'].append(evaluate_episode(base, head, W, A0, B0, b0, A1, B1, b1, seed, T, args.noise, args.eta, args.candidates, True))
        rows['activation_only'].append(activation_only_episode(W, router, A0, B0, b0, A1, B1, b1, seed, T, args.noise, args.eta, args.candidates))
        rows['TTT'].append(ttt_episode(base, A0, B0, b0, A1, B1, b1, seed, T, args.noise, args.ttt_lr, args.candidates))
        rows['oracle'].append(oracle_episode(A0, B0, b0, A1, B1, b1, seed, T, args.noise))
    agg = {n: {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]} for n, vals in rows.items()}
    out = {'seed': args.seed, 'device': str(device),
           'protocol': {'horizon': T, 'test_episodes': args.test_episodes, 'candidates': args.candidates,
                        'noise': args.noise, 'eta': args.eta, 'ttt_lr': args.ttt_lr},
           'models': agg,
           'budgets': {'base_T_params': int(sum(p.numel() for p in base.parameters())),
                       'hidden_gate_params': int(sum(p.numel() for p in head.parameters())),
                       'activation_only_params': int(W.numel() + sum(p.numel() for p in router.parameters())),
                       'TTT_params': int(sum(p.numel() for p in base.parameters()))},
           'stage_times_s': {'base': t_base}}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
