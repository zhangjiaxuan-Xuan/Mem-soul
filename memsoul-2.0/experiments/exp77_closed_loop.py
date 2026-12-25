"""E77: closed-loop control with the E70 hybrid unit.

Hidden-context linear dynamics, random-action clean training, then one-step
candidate-shooting control with base T + hidden-state gate + local residual.
Drift at half.  Compare T_only, T_local, oracle; no cue.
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

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import make_data, make_dynamics
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp70_selfsup_gate import train_head_selfsup, gate_predict


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deadbeat(A, B, b, x, reg=0.05):
    M = B.T @ B + reg * torch.eye(2, device=x.device)
    u = -torch.linalg.solve(M, B.T @ (A @ x + b))
    return u.clamp(-2.0, 2.0)


def controller_step(base, head, R, history, x, candidates, use_residual):
    T = len(history)
    M = candidates.shape[0]
    phi = torch.cat([x.expand(M, 2), candidates, torch.ones(M, 1, device=x.device)], dim=1)  # M,5
    if T > 0:
        prefix = torch.cat([history.unsqueeze(0).expand(M, -1, -1), phi.unsqueeze(1)], dim=1)
    else:
        prefix = phi.unsqueeze(1)
    with torch.no_grad():
        H, out = transformer_hidden(base, prefix)
        pred_base = out[:, -1]
        if use_residual:
            g = torch.softmax(head(H[:, -1]), dim=-1)
            res = torch.einsum("mk,kod,md->mo", g, R, phi)
            pred = pred_base + res
        else:
            g = None
            pred = pred_base
    score = pred.pow(2).sum(-1) + 0.01 * candidates.pow(2).sum(-1)
    idx = int(score.argmin().item())
    return idx, candidates[idx], g[idx] if g is not None else None, pred[idx]


def evaluate_episode(base, head, W, A0, B0, b0, A1, B1, b1, seed, horizon, noise, eta, candidates, use_residual):
    g = torch.Generator(); g.manual_seed(seed)
    x = torch.randn(2, generator=g).to(base_device(base)) * 0.5
    history = torch.zeros(0, 5, device=x.device)
    R = torch.zeros(3, 2, 5, device=x.device)
    pre, post, energy, final = [], [], [], []
    half = horizon // 2
    for t in range(horizon):
        k = (t // 5) % 3
        cand = torch.randn(candidates, 2, generator=g).clamp(-2, 2).to(x.device)
        cand[0] = 0.0
        idx, u, gate, pred = controller_step(base, head, R, history, x, cand, use_residual)
        A, B, b = (A0, B0, b0) if t < half else (A1, B1, b1)
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g).to(x.device)
        (pre if t < half else post).append(x_next.pow(2).sum())
        energy.append(u.pow(2).sum())
        if t == horizon - 1:
            final.append(x_next.pow(2).sum())
        phi = torch.cat([x, u, torch.ones(1, device=x.device)])
        if use_residual:
            phi_obs = torch.cat([x, u, torch.ones(1, device=x.device)])
            err = x_next - pred
            R = R + eta * gate[:, None, None] * err[None, :, None] * phi_obs[None, None, :]
        history = torch.cat([history, phi.unsqueeze(0)], dim=0)
        x = x_next
    return {
        'pre_state_cost': float(torch.stack(pre).mean().item()),
        'post_state_cost': float(torch.stack(post).mean().item()),
        'final_state_cost': float(torch.stack(final).mean().item()),
        'action_energy': float(torch.stack(energy).mean().item()),
    }


def base_device(model):
    return next(model.parameters()).device


def oracle_episode(A0, B0, b0, A1, B1, b1, seed, horizon, noise):
    device = A0[0].device
    g = torch.Generator(); g.manual_seed(seed)
    x = (torch.randn(2, generator=g) * 0.5).to(device)
    pre, post, energy, final = [], [], [], []
    half = horizon // 2
    for t in range(horizon):
        k = (t // 5) % 3
        At, Bt, bt = (A0, B0, b0) if t < half else (A1, B1, b1)
        u = deadbeat(At[k], Bt[k], bt[k], x)
        x_next = At[k] @ x + Bt[k] @ u + bt[k] + noise * torch.randn(2, generator=g).to(device)
        (pre if t < half else post).append(x_next.pow(2).sum())
        energy.append(u.pow(2).sum())
        if t == horizon - 1:
            final.append(x_next.pow(2).sum())
        x = x_next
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
    p.add_argument('--candidates', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    # Training data: random actions, raw hidden context (no cue).
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head = train_head_selfsup(base, Xtr, Ytr, W_em, device)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    rows = {'T_local': [], 'T_only': [], 'oracle': []}
    for e in range(args.test_episodes):
        seed = args.seed + 1000 + e
        rows['T_local'].append(evaluate_episode(base, head, W_em, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, True))
        rows['T_only'].append(evaluate_episode(base, head, W_em, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, False))
        rows['oracle'].append(oracle_episode(A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise))
    agg = {}
    for name, vals in rows.items():
        agg[name] = {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]}
    out = {'seed': args.seed, 'device': str(device), 'horizon': args.horizon,
           'test_episodes': args.test_episodes, 'eta': args.eta, 'models': agg}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
