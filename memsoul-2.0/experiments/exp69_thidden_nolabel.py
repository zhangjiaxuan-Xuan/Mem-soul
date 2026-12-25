"""E69: hidden-state gate trained without true mode labels.

Compare:
  - T_local_Thidden_true: gate trained with true mode labels (diagnostic);
  - T_local_Thidden_filter: gate trained with causal HMM filter targets
    (no true mode labels);
  - T_local_oracle: true-mode gate.
No GRU router is trained; EM experts provide the filter targets.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast
from exp53_hidden_online import make_data
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics
from exp67_oracle_gate import residual_with_gates


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_head(base, Xtr, target, device, hard_labels=False, epochs=300):
    with torch.no_grad():
        H, _ = transformer_hidden(base, Xtr)
    H = H.reshape(-1, H.shape[-1])
    if hard_labels:
        T = F.one_hot(target.reshape(-1), 3).float()
    else:
        T = target.reshape(-1, 3)
    head = nn.Linear(H.shape[1], 3).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        logp = F.log_softmax(head(H), dim=-1)
        loss = -(T * logp).sum(-1).mean()
        loss.backward(); opt.step()
    return head


def gate_predict(head, base, X):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
        return torch.softmax(head(H), dim=-1)


def matched_accuracy(gates, K):
    conf = torch.zeros(3, 3, device=K.device)
    a = gates.argmax(-1)
    for k in range(3):
        for j in range(3):
            conf[k, j] = ((K == k) & (a == j)).float().sum()
    best = max(itertools.permutations(range(3)), key=lambda p: sum(conf[k, p[k]].item() for k in range(3)))
    return sum(conf[k, best[k]].item() for k in range(3)) / conf.sum().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--eta', type=float, default=0.2)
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
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    t1 = time.perf_counter(); W, post = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0); t_em = time.perf_counter() - t1
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    head_true = train_head(base, Xtr, Ktr, device, hard_labels=True)
    head_filter = train_head(base, Xtr, targets, device, hard_labels=False)
    g_true = gate_predict(head_true, base, X)
    g_filter = gate_predict(head_filter, base, X)
    with torch.no_grad():
        bp = base(X)
    gate_oracle = F.one_hot(K.long(), 3).float()
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_local_Thidden_true'] = stream_metrics(residual_with_gates(bp, g_true, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_Thidden_filter'] = stream_metrics(residual_with_gates(bp, g_filter, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_oracle'] = stream_metrics(residual_with_gates(bp, gate_oracle, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'head_true_stream_acc': matched_accuracy(g_true, K),
        'head_filter_stream_acc': matched_accuracy(g_filter, K),
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
