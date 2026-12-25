"""E78: closed-loop full-TTT baseline for the E77 hidden-context control task."""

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

from exp53_hidden_online import make_data, make_dynamics
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ttt_episode(base, A0, B0, b0, A1, B1, b1, seed, horizon, noise, lr, candidates):
    device = next(base.parameters()).device
    m = copy.deepcopy(base).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(seed)
    x = (torch.randn(2, generator=g) * 0.5).to(device)
    history = torch.zeros(0, 5, device=device)
    pre, post, energy, final = [], [], [], []
    half = horizon // 2
    for t in range(horizon):
        k = (t // 5) % 3
        cand = torch.randn(candidates, 2, generator=g).clamp(-2, 2).to(device)
        cand[0] = 0.0
        M = cand.shape[0]
        phi = torch.cat([x.expand(M, 2), cand, torch.ones(M, 1, device=device)], dim=1)
        if len(history) > 0:
            prefix = torch.cat([history.unsqueeze(0).expand(M, -1, -1), phi.unsqueeze(1)], dim=1)
        else:
            prefix = phi.unsqueeze(1)
        with torch.no_grad():
            _, out = transformer_hidden(m, prefix)
            pred = out[:, -1]
        idx = int(pred.pow(2).sum(-1).argmin().item())
        u = cand[idx]
        A, B, b = (A0, B0, b0) if t < half else (A1, B1, b1)
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g).to(device)
        (pre if t < half else post).append(x_next.pow(2).sum())
        energy.append(u.pow(2).sum())
        if t == horizon - 1:
            final.append(x_next.pow(2).sum())
        phi_actual = torch.cat([x, u, torch.ones(1, device=device)])
        # One online TTT update using the observed transition.
        selected = phi_actual.unsqueeze(0).unsqueeze(0) if len(history) == 0 else torch.cat(
            [history.unsqueeze(0), phi_actual.unsqueeze(0).unsqueeze(0)], dim=1
        )
        pred_train = m(selected)[0, -1]
        loss = ((pred_train - x_next) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        history = torch.cat([history, phi_actual.unsqueeze(0)], dim=0)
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
    p.add_argument('--ttt_lrs', nargs='+', type=float, default=[1e-4, 1e-3])
    p.add_argument('--candidates', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device)
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    rows = {}
    for lr in args.ttt_lrs:
        vals = []
        for e in range(args.test_episodes):
            vals.append(ttt_episode(base, A0, B0, b0, A1, B1, b1, args.seed + 1000 + e, args.horizon, args.noise, lr, args.candidates))
        rows[str(lr)] = {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]}
    out = {'seed': args.seed, 'device': str(device), 'horizon': args.horizon,
           'test_episodes': args.test_episodes, 'models': rows}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
