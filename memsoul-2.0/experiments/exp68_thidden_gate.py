"""E68: use base Transformer hidden states as the gate (co-design).

E67 showed the GRU router is the bottleneck: oracle gate is much better.
Here a linear gate is trained on base T hidden states (clean train) to infer
the hidden mode; the same frozen base T + per-mode local residual is used.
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

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast
from exp53_hidden_online import make_data
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics
from exp67_oracle_gate import residual_with_gates


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_hidden_gate(base, Xtr, Ktr, device):
    with torch.no_grad():
        H, _ = transformer_hidden(base, Xtr)
    H = H.reshape(-1, H.shape[-1]); y = Ktr.reshape(-1)
    head = nn.Linear(H.shape[1], 3).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad(); loss = F.cross_entropy(head(H), y); loss.backward(); opt.step()
    return head


def gate_predict(head, base, X):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
        return torch.softmax(head(H), dim=-1)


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
    t2 = time.perf_counter(); targets = hmm_filter_targets_fast(Xtr, Ytr, W); router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router); t_router = time.perf_counter() - t2
    head = train_hidden_gate(base, Xtr, Ktr, device)
    gates_th = gate_predict(head, base, X)
    th_acc = (gates_th.argmax(-1) == K).float().mean().item()
    with torch.no_grad():
        bp = base(X)
        gates_router = router(X).detach()
    gate_oracle = F.one_hot(K.long(), 3).float()
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_shared'] = stream_metrics(residual_with_gates(bp, gates_router, X, Y, args.eta, local=False), Y, K, phase)
    rows['T_local_router'] = stream_metrics(residual_with_gates(bp, gates_router, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_Thidden'] = stream_metrics(residual_with_gates(bp, gates_th, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_oracle'] = stream_metrics(residual_with_gates(bp, gate_oracle, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'Thidden_gate_stream_acc': th_acc,
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'router': t_router},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
