"""E81: DAgger with drift rollouts for the E77 closed-loop control task."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import make_data, make_dynamics
from exp62_forgetting import train_base
from exp70_selfsup_gate import train_head_selfsup
from exp77_closed_loop import controller_step, evaluate_episode


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_drift(base, head, W, A0, B0, b0, A1, B1, b1, seed, horizon, noise, eta, candidates):
    device = next(base.parameters()).device
    g = torch.Generator(); g.manual_seed(seed)
    x = (torch.randn(2, generator=g) * 0.5).to(device)
    history = torch.zeros(0, 5, device=device)
    R = torch.zeros(3, 2, 5, device=device)
    X, Y = [], []
    half = horizon // 2
    for t in range(horizon):
        k = (t // 5) % 3
        cand = torch.randn(candidates, 2, generator=g).clamp(-2, 2).to(device)
        cand[0] = 0.0
        idx, u, gate, pred = controller_step(base, head, R, history, x, cand, True)
        A, B, b = (A0, B0, b0) if t < half else (A1, B1, b1)
        y = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g).to(device)
        phi = torch.cat([x, u, torch.ones(1, device=device)])
        X.append(phi); Y.append(y)
        err = y - pred
        R = R + eta * gate[:, None, None] * err[None, :, None] * phi[None, None, :]
        history = torch.cat([history, phi.unsqueeze(0)], dim=0)
        x = y
    return torch.stack(X), torch.stack(Y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=40)
    p.add_argument('--test_episodes', type=int, default=10)
    p.add_argument('--control_episodes', type=int, default=40)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--candidates', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head = train_head_selfsup(base, Xtr, Ytr, W_em, device)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    cx, cy = [], []
    for e in range(args.control_episodes):
        x, y = collect_drift(base, head, W_em, A0, B0, b0, A1, B1, b1, args.seed + 2000 + e, args.horizon, args.noise, args.eta, args.candidates)
        cx.append(x); cy.append(y)
    Xctl = torch.stack(cx); Yctl = torch.stack(cy)
    Xall = torch.cat([Xtr, Xctl], dim=0); Yall = torch.cat([Ytr, Yctl], dim=0)
    base2 = train_base(Xall, Yall, args.seed, args.epochs, device)
    W2, post2 = fit_hmm_em_fast(Xall, Yall, K=3)
    head2 = train_head_selfsup(base2, Xall, Yall, W2, device)
    rows = {'T_local_dagger_drift': [], 'T_only_dagger_drift': []}
    for e in range(args.test_episodes):
        seed = args.seed + 1000 + e
        rows['T_local_dagger_drift'].append(evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, True))
        rows['T_only_dagger_drift'].append(evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, False))
    agg = {name: {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]} for name, vals in rows.items()}
    out = {'seed': args.seed, 'device': str(device), 'control_episodes': args.control_episodes,
           'horizon': args.horizon, 'models': agg}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
