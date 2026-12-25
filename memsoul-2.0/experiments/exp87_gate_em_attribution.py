"""E87: gate/EM attribution under unified P1.

Compare hidden gates trained from true labels, filter teacher, self-supervised
EM experts, self-supervised random experts, oracle, and uniform.  Same base T,
same residual online adaptation.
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

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast
from exp53_hidden_online import make_data
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics
from exp67_oracle_gate import residual_with_gates
from exp69_thidden_nolabel import train_head, matched_accuracy
from exp70_selfsup_gate import train_head_selfsup, gate_predict


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    Xtr, Ytr, Ktr = make_data(args.seed + 11, 80, T, args.noise, False)
    X, Y, K, phase = make_stream_data(args.seed + 33, args.n_clean, args.n_drift, T, args.noise)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    X, Y, K = X.to(device), Y.to(device), K.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, _ = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    W_rand = torch.randn_like(W) * 0.3

    # Same head initialization for all learned gates.
    init_seed = args.seed + 999
    torch.manual_seed(init_seed)
    head_true = train_head(base, Xtr, Ktr, device, hard_labels=True)
    torch.manual_seed(init_seed)
    head_filter = train_head(base, Xtr, targets, device, hard_labels=False)
    torch.manual_seed(init_seed)
    head_selfsup = train_head_selfsup(base, Xtr, Ytr, W, device)
    torch.manual_seed(init_seed)
    head_random = train_head_selfsup(base, Xtr, Ytr, W_rand, device)

    with torch.no_grad():
        bp = base(X)
    gates = {
        'true': gate_predict(head_true, base, X),
        'filter': gate_predict(head_filter, base, X),
        'selfsup': gate_predict(head_selfsup, base, X),
        'selfsup_randomW': gate_predict(head_random, base, X),
        'oracle': F.one_hot(K.long(), 3).float(),
        'uniform': torch.ones(*K.shape, 3, device=device, dtype=torch.float32) / 3,
    }
    rows = {'T_only': stream_metrics(bp, Y, K, phase)}
    gate_acc = {}
    for name, g in gates.items():
        rows[f'T_local_{name}'] = stream_metrics(residual_with_gates(bp, g, X, Y, args.eta, local=True), Y, K, phase)
        gate_acc[name] = matched_accuracy(g, K)
    out = {'seed': args.seed, 'device': str(device),
           'protocol': {'horizon': T, 'n_clean': args.n_clean, 'n_drift': args.n_drift, 'noise': args.noise},
           'gate_acc': gate_acc, 'models': rows,
           'stage_times_s': {'base': t_base, 'em': t_em}}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
