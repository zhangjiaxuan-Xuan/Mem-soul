"""E83: validation-selected activation residual on the E82 two-round DAgger model."""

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
from exp77_closed_loop import evaluate_episode
from exp80_dagger_control import collect_episode
from exp81_dagger_drift import collect_drift


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed + 33, 3)
    A0 = [a.to(device) for a in A0]; B0 = [b.to(device) for b in B0]; b0 = [b.to(device) for b in b0]
    A1 = [a.to(device) for a in A1]; B1 = [b.to(device) for b in B1]; b1 = [b.to(device) for b in b1]
    # Round 0: initial random-action model.
    base0 = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    W0, _ = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head0 = train_head_selfsup(base0, Xtr, Ytr, W0, device)
    # Round 1: clean control rollouts.
    cx0, cy0 = [], []
    for e in range(args.control_episodes):
        x, y = collect_episode(base0, head0, W0, A0, B0, b0, args.seed + 2000 + e, args.horizon, args.noise, args.eta, args.candidates)
        cx0.append(x); cy0.append(y)
    X1 = torch.cat([Xtr, torch.stack(cx0)], dim=0)
    Y1 = torch.cat([Ytr, torch.stack(cy0)], dim=0)
    base1 = train_base(X1, Y1, args.seed, args.epochs, device)
    W1, _ = fit_hmm_em_fast(X1, Y1, K=3)
    head1 = train_head_selfsup(base1, X1, Y1, W1, device)
    # Round 2: drift control rollouts with the improved model.
    cx1, cy1 = [], []
    for e in range(args.control_episodes):
        x, y = collect_drift(base1, head1, W1, A0, B0, b0, A1, B1, b1, args.seed + 4000 + e, args.horizon, args.noise, args.eta, args.candidates)
        cx1.append(x); cy1.append(y)
    X2 = torch.cat([Xtr, torch.stack(cx0), torch.stack(cx1)], dim=0)
    Y2 = torch.cat([Ytr, torch.stack(cy0), torch.stack(cy1)], dim=0)
    base2 = train_base(X2, Y2, args.seed, args.epochs, device)
    W2, _ = fit_hmm_em_fast(X2, Y2, K=3)
    head2 = train_head_selfsup(base2, X2, Y2, W2, device)
    # Validation selection: local residual vs no residual, based on final cost.
    val_local, val_only = [], []
    for e in range(args.test_episodes):
        vseed = args.seed + 3000 + e
        val_local.append(evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, vseed, args.horizon, args.noise, args.eta, args.candidates, True))
        val_only.append(evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, vseed, args.horizon, args.noise, args.eta, args.candidates, False))
    v_local = float(sum(v['final_state_cost'] for v in val_local) / len(val_local))
    v_only = float(sum(v['final_state_cost'] for v in val_only) / len(val_only))
    use_residual = v_local < v_only
    rows = {'T_local_two_round': [], 'T_only_two_round': [], 'selected': []}
    for e in range(args.test_episodes):
        seed = args.seed + 1000 + e
        pl = evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, True)
        po = evaluate_episode(base2, head2, W2, A0, B0, b0, A1, B1, b1, seed, args.horizon, args.noise, args.eta, args.candidates, False)
        rows['T_local_two_round'].append(pl)
        rows['T_only_two_round'].append(po)
        rows['selected'].append(pl if use_residual else po)
    agg = {name: {k: float(sum(v[k] for v in vals) / len(vals)) for k in vals[0]} for name, vals in rows.items()}
    out = {'seed': args.seed, 'device': str(device), 'control_episodes': args.control_episodes,
           'horizon': args.horizon, 'validation_final_local': v_local,
           'validation_final_only': v_only, 'use_residual': bool(use_residual), 'models': agg}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
