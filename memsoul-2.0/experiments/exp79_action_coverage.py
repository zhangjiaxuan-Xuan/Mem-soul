"""E79: action-distribution coverage for closed-loop control.

E77 trained base T on random actions N(0,0.5) but controlled with actions
sampled N(0,1) clamped to [-2,2].  Here base T is trained on N(0,1)
actions and the same E77 closed-loop controller is evaluated.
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

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import make_dynamics
from exp62_forgetting import train_base
from exp70_selfsup_gate import train_head_selfsup
from exp77_closed_loop import evaluate_episode


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_train(seed, episodes, horizon, noise, action_std, K=3):
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, K)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, Ks = [], [], []
    for _ in range(episodes):
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, ks = [], [], []
        for t in range(horizon):
            k = (t // 5) % K
            u = torch.randn(2, generator=g) * action_std
            phi = torch.cat([x, u, torch.ones(1)])
            nxt = A0[k] @ x + B0[k] @ u + b0[k] + noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(nxt); ks.append(k); x = nxt
        X.append(torch.stack(xs)); Y.append(torch.stack(ys)); Ks.append(torch.tensor(ks))
    return torch.stack(X), torch.stack(Y), torch.stack(Ks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=40)
    p.add_argument('--test_episodes', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--action_std', type=float, default=1.0)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--candidates', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    Xtr, Ytr, Ktr = make_train(args.seed + 11, 80, args.horizon, args.noise, args.action_std)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head = train_head_selfsup(base, Xtr, Ytr, W_em, device)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    rows = {'T_local': [], 'T_only': []}
    for e in range(args.test_episodes):
        seed = args.seed + 1000 + e
        for name, use_residual in [('T_local', True), ('T_only', False)]:
            rows[name].append(evaluate_episode(base, head, W_em, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, use_residual))
    agg = {name: {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]} for name, vals in rows.items()}
    out = {'seed': args.seed, 'device': str(device), 'action_std': args.action_std,
           'horizon': args.horizon, 'test_episodes': args.test_episodes, 'models': agg}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
