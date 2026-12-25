"""E71: can the gate + experts be trained without EM?

Jointly train 3 linear experts and a hidden-state gate on clean data using
only mixture prediction MSE.  No true mode labels, no EM, no filter teacher.
Compare with an EM-initialized expert/gate baseline in the same run.
"""

from __future__ import annotations

import argparse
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

from fast_activation import fit_hmm_em_fast
from exp53_hidden_online import make_data
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import make_stream_data, stream_metrics
from exp67_oracle_gate import residual_with_gates
from exp69_thidden_nolabel import matched_accuracy, gate_predict


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_joint_gate(base, X, Y, device, epochs=500, K=3):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
    H = H.reshape(-1, H.shape[-1]); D = X.shape[-1]
    Xf = X.reshape(-1, D); Yf = Y.reshape(-1, Y.shape[-1])
    W = nn.Parameter(torch.randn(K, 2, D, device=device) * 0.3)
    head = nn.Linear(H.shape[1], K).to(device)
    opt = torch.optim.Adam([W, *head.parameters()], lr=0.05)
    for _ in range(epochs):
        g = F.softmax(head(H), dim=-1)
        expert = torch.einsum("nd,kod->nko", Xf, W)
        pred = (g.unsqueeze(-1) * expert).sum(1)
        loss = ((pred - Yf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W, head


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
    t1 = time.perf_counter(); W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3); t_em = time.perf_counter() - t1
    # EM-initialized gate baseline: train head against fixed EM experts' mixture.
    with torch.no_grad():
        H, _ = transformer_hidden(base, Xtr)
    H = H.reshape(-1, H.shape[-1]); Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    expert_em = torch.einsum("nd,kod->nko", Xf, W_em)
    head_em = nn.Linear(H.shape[1], 3).to(device); opt_em = torch.optim.Adam(head_em.parameters(), lr=0.05)
    for _ in range(500):
        g = F.softmax(head_em(H), dim=-1)
        pred = (g.unsqueeze(-1) * expert_em).sum(1)
        loss = ((pred - Yf) ** 2).mean()
        opt_em.zero_grad(); loss.backward(); opt_em.step()
    t2 = time.perf_counter(); W_joint, head_joint = train_joint_gate(base, Xtr, Ytr, device, args.epochs); t_joint = time.perf_counter() - t2
    g_em = gate_predict(head_em, base, X)
    g_joint = gate_predict(head_joint, base, X)
    with torch.no_grad():
        bp = base(X)
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_local_EMgate'] = stream_metrics(residual_with_gates(bp, g_em, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_jointgate'] = stream_metrics(residual_with_gates(bp, g_joint, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'gate_EM_stream_acc': matched_accuracy(g_em, K),
        'gate_joint_stream_acc': matched_accuracy(g_joint, K),
        'models': rows,
        'stage_times_s': {'base': t_base, 'em': t_em, 'joint_gate': t_joint},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
