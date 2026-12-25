"""E86: residual switch conditions: base-T training coverage + validation selection.

Three base-T conditions with a common clean set:
  clean80: 80 clean episodes (P1 baseline)
  clean160: 80 clean + 80 extra clean
  clean80_drift80: 80 clean + 80 all-drift episodes
Same EM/gate trained on the common clean 80.  Compare T_only/T_local on
validation and test, and a validation-selected residual policy.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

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


def eval_pair(base, head, X, Y, K, phase, eta):
    with torch.no_grad():
        bp = base(X)
        g = gate_predict(head, base, X)
    only = stream_metrics(bp, Y, K, phase)
    local = stream_metrics(residual_with_gates(bp, g, X, Y, eta, local=True), Y, K, phase)
    return only, local, g


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon
    Xc, Yc, _ = make_data(args.seed + 11, 80, T, args.noise, False)
    Xextra, Yextra, _ = make_data(args.seed + 111, 80, T, args.noise, False)
    Xdrift, Ydrift, _, _ = make_stream_data(args.seed + 211, 0, 80, T, args.noise)
    Xc, Yc = Xc.to(device), Yc.to(device)
    Xextra, Yextra = Xextra.to(device), Yextra.to(device)
    Xdrift, Ydrift = Xdrift.to(device), Ydrift.to(device)
    Xtest, Ytest, Ktest, phtest = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, T, args.noise)
    Xval, Yval, Kval, phval = make_stream_data(args.seed + 77, args.n_clean, args.n_drift, T, args.noise)
    Xtest, Ytest, Ktest = Xtest.to(device), Ytest.to(device), Ktest.to(device)
    Xval, Yval, Kval = Xval.to(device), Yval.to(device), Kval.to(device)

    # EM/gate on the common clean set, shared across base-T conditions.
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    W, _ = fit_hmm_em_fast(Xc, Yc, K=3, W0=W0)
    conditions = {
        'clean80': (Xc, Yc),
        'clean160': (torch.cat([Xc, Xextra], 0), torch.cat([Yc, Yextra], 0)),
        'clean80_drift80': (torch.cat([Xc, Xdrift], 0), torch.cat([Yc, Ydrift], 0)),
    }
    out = {'seed': args.seed, 'device': str(device), 'eta': args.eta,
           'protocol': {'horizon': T, 'n_clean': args.n_clean, 'n_drift': args.n_drift, 'noise': args.noise},
           'conditions': {}, 'stage_times_s': {}}
    for name, (Xtr, Ytr) in conditions.items():
        t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
        t1 = time.perf_counter(); head = train_head_selfsup(base, Xc, Yc, W, device); t_head = time.perf_counter() - t1
        val_only, val_local, g_val = eval_pair(base, head, Xval, Yval, Kval, phval, args.eta)
        test_only, test_local, g_test = eval_pair(base, head, Xtest, Ytest, Ktest, phtest, args.eta)
        val_mean_only = sum(val_only[k] for k in ('clean', 'drift', 'return')) / 3
        val_mean_local = sum(val_local[k] for k in ('clean', 'drift', 'return')) / 3
        use_residual = val_mean_local < val_mean_only
        selected = test_local if use_residual else test_only
        out['conditions'][name] = {
            'val': {'T_only': val_only, 'T_local': val_local, 'val_mean_only': val_mean_only,
                    'val_mean_local': val_mean_local, 'use_residual': bool(use_residual)},
            'test': {'T_only': test_only, 'T_local': test_local, 'selected': selected,
                     'gate_acc': matched_accuracy(g_test, Ktest)},
            'base_params': int(sum(p.numel() for p in base.parameters())),
            'head_params': int(sum(p.numel() for p in head.parameters())),
        }
        out['stage_times_s'][name] = {'base': t_base, 'head': t_head}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
