"""E74: EM warm-up + joint fine-tuning for the K=4 hidden-state gate.

E73 (K=4) showed self-supervised gate accuracy 0.922.  E72 showed EM warm-up
helps at K=3.  Test the same stabilizer at K=4.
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
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import stream_metrics
from exp73_four_modes import (
    make_clean, make_stream, train_gate_selfsup, gate_predict,
    residual_gate, matched_acc,
)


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
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--finetune_epochs', type=int, default=100)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    T = args.horizon; K = 4
    Xtr, Ytr, Ktr = make_clean(args.seed + 11, 80, T, 0.05, K)
    X, Y, Ks, phase = make_stream(args.seed + 33, args.n_clean, args.n_drift, T, 0.05, K)
    Xtr, Ytr, Ktr = Xtr.to(device), Ytr.to(device), Ktr.to(device)
    X, Y, Ks = X.to(device), Y.to(device), Ks.to(device)
    t0 = time.perf_counter(); base = train_base(Xtr, Ytr, args.seed, args.epochs, device); t_base = time.perf_counter() - t0
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=K)
    head_self = train_gate_selfsup(base, Xtr, Ytr, W_em, device)
    g_self = gate_predict(head_self, base, X)
    # EM warm-up + joint gate/experts fine-tuning.
    W_warm = nn.Parameter(W_em.clone())
    with torch.no_grad():
        Htr, _ = transformer_hidden(base, Xtr)
    Htr = Htr.reshape(-1, Htr.shape[-1])
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    head_warm = train_gate_selfsup(base, Xtr, Ytr, W_em, device)
    opt = torch.optim.Adam([W_warm, *head_warm.parameters()], lr=0.01)
    for _ in range(args.finetune_epochs):
        g = F.softmax(head_warm(Htr), dim=-1)
        expert = torch.einsum("nd,kod->nko", Xf, W_warm)
        pred = (g.unsqueeze(-1) * expert).sum(1)
        loss = ((pred - Yf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    g_warm = gate_predict(head_warm, base, X)
    with torch.no_grad():
        bp = base(X)
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, Ks, phase)
    rows['T_local_selfsup'] = stream_metrics(residual_gate(bp, g_self, X, Y, args.eta), Y, Ks, phase)
    rows['T_local_EMwarm'] = stream_metrics(residual_gate(bp, g_warm, X, Y, args.eta), Y, Ks, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'gate_selfsup_acc': matched_acc(g_self, Ks),
        'gate_EMwarm_acc': matched_acc(g_warm, Ks),
        'models': rows,
        'stage_times_s': {'base': t_base},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
