"""E72: stabilizing no-label gate training with restarts / EM warm-up.

Compare:
  - EM experts + self-supervised hidden gate (baseline);
  - EM warm-up + joint MSE fine-tuning of experts and gate;
  - multiple random-restart joint training, select by clean mixture MSE.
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
from exp70_selfsup_gate import train_head_selfsup
from exp71_noem_gate import train_joint_gate


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mixture_mse(base, X, Y, W, head):
    with torch.no_grad():
        H, _ = transformer_hidden(base, X)
    H = H.reshape(-1, H.shape[-1])
    Xf = X.reshape(-1, X.shape[-1])
    Yf = Y.reshape(-1, Y.shape[-1])
    g = torch.softmax(head(H), dim=-1)
    expert = torch.einsum("nd,kod->nko", Xf, W)
    pred = (g.unsqueeze(-1) * expert).sum(1)
    return float(((pred - Yf) ** 2).mean().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--n_clean', type=int, default=10)
    p.add_argument('--n_drift', type=int, default=10)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--restarts', type=int, default=5)
    p.add_argument('--finetune_epochs', type=int, default=100)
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
    W_em, post = fit_hmm_em_fast(Xtr, Ytr, K=3)
    head_em = train_head_selfsup(base, Xtr, Ytr, W_em, device, 500)
    g_em = gate_predict(head_em, base, X)
    with torch.no_grad():
        bp = base(X)
    # EM warm start + joint fine-tune.
    W_warm = nn.Parameter(W_em.clone())
    head_warm = train_head_selfsup(base, Xtr, Ytr, W_em, device, 500)
    opt = torch.optim.Adam([W_warm, *head_warm.parameters()], lr=0.01)
    with torch.no_grad():
        Htr, _ = transformer_hidden(base, Xtr)
    Htr = Htr.reshape(-1, Htr.shape[-1])
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2)
    for _ in range(args.finetune_epochs):
        g = F.softmax(head_warm(Htr), dim=-1)
        expert = torch.einsum("nd,kod->nko", Xf, W_warm)
        pred = (g.unsqueeze(-1) * expert).sum(1)
        loss = ((pred - Yf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    g_warm = gate_predict(head_warm, base, X)
    # Multiple restarts, select by clean mixture MSE.
    t1 = time.perf_counter()
    restarts = []
    for r in range(args.restarts):
        W_r, head_r = train_joint_gate(base, Xtr, Ytr, device, args.epochs)
        mse = mixture_mse(base, Xtr, Ytr, W_r, head_r)
        restarts.append((mse, W_r, head_r))
    restarts.sort(key=lambda x: x[0])
    _, W_sel, head_sel = restarts[0]
    g_sel = gate_predict(head_sel, base, X)
    t_restart = time.perf_counter() - t1
    rows = {}
    rows['T_only'] = stream_metrics(bp, Y, K, phase)
    rows['T_local_EMgate'] = stream_metrics(residual_with_gates(bp, g_em, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_EMwarm_joint'] = stream_metrics(residual_with_gates(bp, g_warm, X, Y, args.eta, local=True), Y, K, phase)
    rows['T_local_joint_restart'] = stream_metrics(residual_with_gates(bp, g_sel, X, Y, args.eta, local=True), Y, K, phase)
    out = {
        'seed': args.seed, 'device': str(device), 'eta': args.eta,
        'restart_clean_mse': [r[0] for r in restarts],
        'gate_EM_acc': matched_accuracy(g_em, K),
        'gate_EMwarm_acc': matched_accuracy(g_warm, K),
        'gate_restart_acc': matched_accuracy(g_sel, K),
        'models': rows,
        'stage_times_s': {'base': t_base, 'restarts': t_restart},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
