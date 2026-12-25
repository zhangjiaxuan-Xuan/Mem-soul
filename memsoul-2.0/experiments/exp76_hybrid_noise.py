"""E76: hybrid Transformer + hidden gate + local residual under noise/mask.

E56 tested activation-only under noise/mask; here the E65 hybrid is tested:
frozen base T, hidden-state self-supervised gate, per-mode local residual,
and full TTT baselines.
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

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import make_data
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics
from exp67_oracle_gate import residual_with_gates
from exp69_thidden_nolabel import matched_accuracy
from exp70_selfsup_gate import train_head_selfsup, gate_predict


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ttt_stream(base, X, Y, lr):
    m = copy.deepcopy(base); opt = torch.optim.Adam(m.parameters(), lr=lr)
    P = torch.zeros_like(Y)
    for e in range(X.shape[0]):
        for t in range(X.shape[1]):
            pred = m(X[e:e+1, :t+1])[0, -1]
            P[e, t] = pred.detach()
            loss = ((pred - Y[e, t]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--noise', type=float, default=0.1)
    p.add_argument('--ttt_lrs', nargs='+', type=float, default=[1e-4, 1e-3])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, T, 0.05, False)
    X, Y, K, phase = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, T, 0.05)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    X, Y, K = X.to(device), Y.to(device), K.to(device)
    g = torch.Generator(); g.manual_seed(args.seed + 999)
    Xnoise = X.clone(); Xnoise[:, :, :2] = Xnoise[:, :, :2] + args.noise * torch.randn(Xnoise[:, :, :2].shape, generator=g).to(device)
    Xmask = X.clone(); Xmask[:, :, 1] = 0.0
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head = train_head_selfsup(base, Xtr, Ytr, W_em, device)
    rows = {}
    for name, Xin in [('clean', X), ('noise', Xnoise), ('mask', Xmask)]:
        with torch.no_grad():
            bp = base(Xin)
        gates = gate_predict(head, base, Xin)
        rows[name] = {
            'gate_acc': matched_accuracy(gates, K),
            'T_only': stream_metrics(bp, Y, K, phase),
            'T_local': stream_metrics(residual_with_gates(bp, gates, Xin, Y, args.eta, local=True), Y, K, phase),
        }
        for lr in args.ttt_lrs:
            rows[name][f'TTT_{lr}'] = stream_metrics(ttt_stream(base, Xin, Y, lr), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'noise': args.noise, 'models': rows,
        'stage_times_s': {'base': t_base},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
