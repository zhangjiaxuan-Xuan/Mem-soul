"""E90: online step cost: params/state, FLOPs and latency.

Compare T_only, T_local, activation-only, and TTT on the P1 horizon-120 stream.
Latency is measured per step (prefix forward + online update where applicable).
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
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(EXP))

from fast_activation import fit_hmm_em_fast, hmm_filter_targets_fast, GRURouterFast, train_router_fast
from exp53_hidden_online import make_data
from exp59_attribution import transformer_hidden
from exp62_forgetting import train_base
from exp65_continual import make_stream_data
from exp70_selfsup_gate import train_head_selfsup, gate_predict
from exp73_four_modes import residual_gate


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def latency_forward(base, X, repeat=3):
    device = next(base.parameters()).device
    for t in range(3):
        with torch.no_grad(): base(X[:1, :t + 1])
    sync(device); t0 = time.perf_counter()
    for _ in range(repeat):
        for t in range(X.shape[1]):
            with torch.no_grad(): base(X[:1, :t + 1])
    sync(device); return (time.perf_counter() - t0) / (repeat * X.shape[1]) * 1000


def latency_local(base, head, W, X, Y, eta=0.2, repeat=3):
    device = next(base.parameters()).device
    n = len(X); T = X.shape[1]
    for _ in range(repeat):
        R = torch.zeros(3, 2, 5, device=device)
        for t in range(T):
            with torch.no_grad():
                H, out = transformer_hidden(base, X[:1, :t + 1])
                gate = torch.softmax(head(H[:, -1]), -1)
                pred = out[:, -1] + torch.einsum('mk,kod,md->mo', gate, R, X[:1, t])
            err = Y[:1, t] - pred
            R = R + eta * gate[0, :, None, None] * err[0][None, :, None] * X[:1, t][0][None, None, :]
    sync(device); t0 = time.perf_counter()
    for _ in range(repeat):
        R = torch.zeros(3, 2, 5, device=device)
        for t in range(T):
            with torch.no_grad():
                H, out = transformer_hidden(base, X[:1, :t + 1])
                gate = torch.softmax(head(H[:, -1]), -1)
                pred = out[:, -1] + torch.einsum('mk,kod,md->mo', gate, R, X[:1, t])
            err = Y[:1, t] - pred
            R = R + eta * gate[0, :, None, None] * err[0][None, :, None] * X[:1, t][0][None, None, :]
    sync(device); return (time.perf_counter() - t0) / (repeat * T) * 1000


def latency_activation(router, W, X, Y, eta=0.2, repeat=3):
    device = next(router.parameters()).device; E, T, _ = X.shape
    W0 = W.detach().clone()
    for _ in range(repeat):
        Wl = W0.clone()
        for e in range(E):
            for t in range(T):
                with torch.no_grad():
                    g = router(X[e:e + 1, :t + 1])[0, -1]
                    pred = torch.einsum('k,kod,d->o', g, Wl, X[e, t])
                err = Y[e, t] - pred
                Wl = Wl + eta * g[:, None, None] * err[None, :, None] * X[e, t][None, None, :]
    sync(device); t0 = time.perf_counter()
    for _ in range(repeat):
        Wl = W0.clone()
        for e in range(E):
            for t in range(T):
                with torch.no_grad():
                    g = router(X[e:e + 1, :t + 1])[0, -1]
                    pred = torch.einsum('k,kod,d->o', g, Wl, X[e, t])
                err = Y[e, t] - pred
                Wl = Wl + eta * g[:, None, None] * err[None, :, None] * X[e, t][None, None, :]
    sync(device); return (time.perf_counter() - t0) / (repeat * E * T) * 1000


def latency_ttt(base, X, Y, lr=1e-4, repeat=2):
    device = next(base.parameters()).device; E, T, _ = X.shape
    t0 = time.perf_counter()
    for _ in range(repeat):
        m = copy.deepcopy(base); opt = torch.optim.Adam(m.parameters(), lr=lr)
        for e in range(E):
            for t in range(T):
                pred = m(X[e:e + 1, :t + 1])[0, -1]
                loss = ((pred - Y[e, t]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
    sync(device); return (time.perf_counter() - t0) / (repeat * E * T) * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--eta', type=float, default=0.2)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (args.device if args.device != 'auto' else 'cpu'))
    set_seed(args.seed); torch.set_num_threads(args.threads)
    Xtr, Ytr, _ = make_data(args.seed + 11, 80, args.horizon, args.noise, False)
    X, Y, K, phase = make_stream_data(args.seed + 33, 10, 10, args.horizon, args.noise)
    Xtr, Ytr = Xtr.to(device), Ytr.to(device); X, Y, K = X.to(device), Y.to(device), K.to(device)
    base = train_base(Xtr, Ytr, args.seed, args.epochs, device)
    W0 = torch.randn(3, 2, 5, device=device) * 0.3
    W, _ = fit_hmm_em_fast(Xtr, Ytr, K=3, W0=W0)
    head = train_head_selfsup(base, Xtr, Ytr, W, device)
    targets = hmm_filter_targets_fast(Xtr, Ytr, W)
    router = GRURouterFast(8, 3).to(device); train_router_fast(W, Xtr, Ytr, targets, router)
    budgets = {
        'base_T_params': int(sum(p.numel() for p in base.parameters())),
        'hidden_head_params': int(sum(p.numel() for p in head.parameters())),
        'per_mode_residual_params': 30,
        'activation_only_params': int(W.numel() + sum(p.numel() for p in router.parameters())),
        'T_local_state': 30,
        'T_shared_state': 10,
        'activation_only_state': int(W.numel()),
    }
    flops_out = {}
    def local_forward():
        with torch.no_grad():
            H, out = transformer_hidden(base, X[:1])
            g = torch.softmax(head(H[:, -1]), dim=-1)
            R = torch.zeros(3, 2, 5, device=device)
            return out[:, -1] + torch.einsum('mk,kod,md->mo', g, R, X[:1, -1])
    def activation_forward():
        with torch.no_grad():
            g = router(X[:1])[:, -1]
            return torch.einsum('mk,kod,md->mo', g, W, X[:1, -1])
    with torch.no_grad():
        flops_out['T_only_forward_120'] = flops(lambda: base(X[:1]))
        flops_out['T_local_forward_120'] = flops(local_forward)
        flops_out['activation_only_forward_120'] = flops(activation_forward)
    # TTT forward+backward one step (prefix 1), plus full forward.
    m = copy.deepcopy(base); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    def one_ttt():
        pred = m(X[:1, :1])[0, -1]
        loss = ((pred - Y[:1, 0]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    flops_out['TTT_update_one_step'] = flops(one_ttt)
    lat = {
        'T_only_ms_per_step': latency_forward(base, X, args.repeat),
        'T_local_ms_per_step': latency_local(base, head, W, X, Y, args.eta, args.repeat),
        'activation_only_ms_per_step': latency_activation(router, W, X, Y, args.eta, args.repeat),
        'TTT_ms_per_step': latency_ttt(base, X, Y, 1e-4, 2),
    }
    out = {'seed': args.seed, 'device': str(device), 'budgets': budgets,
           'flops': flops_out, 'latency_ms': lat,
           'note': 'T_local latency includes base prefix forward, gate and residual update; TTT includes forward/backward/Adam.'}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
