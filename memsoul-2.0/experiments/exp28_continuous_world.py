"""E28: continuous-world probe (switching linear dynamics).

State x in R^2, action u in R^2, context k in {0,1,2}; dynamics
x_{t+1} = A_k x_t + B_k u_t + b_k + noise.  The model is a gated linear
activation core: fixed features phi=[x,u,1], one expert W_k per context, and
a context gate.  Test with context switches and a mid-episode dynamics drift:
online local adaptation updates only the active expert, while a shared-weight
model updates one matrix across all contexts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)


def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def make_dynamics(seed, k_modes=3):
    g = torch.Generator(); g.manual_seed(seed)
    angles = [0.0, 0.8, -0.9][:k_modes]
    A0, B0, b0 = [], [], []
    for k in range(k_modes):
        A0.append(0.9 * rotation(angles[k]))
        B0.append(torch.randn(2, 2, generator=g) * 0.15)
        b0.append(torch.randn(2, generator=g) * 0.05)
    # post-drift dynamics: rotated slightly and different input map
    A1, B1, b1 = [], [], []
    for k in range(k_modes):
        A1.append(0.85 * rotation(angles[k] + 0.5))
        B1.append(torch.randn(2, 2, generator=g) * 0.15)
        b1.append(torch.randn(2, generator=g) * 0.05)
    return (A0, B0, b0), (A1, B1, b1)


def simulate(A, B, b, context_seq, horizon, noise, g):
    x = torch.randn(2, generator=g) * 0.5
    xs, us, ys, ctxs = [], [], [], []
    for t in range(horizon):
        k = int(context_seq[t])
        u = torch.randn(2, generator=g) * 0.5
        phi = torch.cat([x, u, torch.ones(1)])
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
        xs.append(phi)
        us.append(u)
        ys.append(x_next)
        ctxs.append(k)
        x = x_next
    return torch.stack(xs), torch.stack(ys), torch.tensor(ctxs)


def make_dataset(seed, mode, n_episodes, horizon, noise):
    g = torch.Generator(); g.manual_seed(seed)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(seed, 3)
    A, B, b = (A0, B0, b0) if mode == "train" else (A0, B0, b0)
    Xs, Ys, Cs = [], [], []
    for _ in range(n_episodes):
        seq = torch.randint(0, 3, (horizon,), generator=g)
        X, Y, C = simulate(A, B, b, seq, horizon, noise, g)
        Xs.append(X); Ys.append(Y); Cs.append(C)
    return torch.stack(Xs), torch.stack(Ys), torch.stack(Cs), (A1, B1, b1)


def fit_ridge(X, Y, ridge=1e-2):
    # X: (N,f), Y: (N,d); solve (X^T X + lambda I) W = X^T Y
    XtX = X.T @ X + ridge * torch.eye(X.shape[1])
    return torch.linalg.solve(XtX, X.T @ Y).T  # (d,f)


def mse(pred, target):
    return float(((pred - target) ** 2).mean().item())


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ctr, _ = make_dataset(args.seed + 11, "train", args.train_episodes, args.horizon, args.noise)
    Xte, Yte, Cte, (A1, B1, b1) = make_dataset(args.seed + 22, "test", args.test_episodes, args.horizon, args.noise)
    # Flatten training transitions per context for offline W_k
    K = args.k_modes
    Xf = Xtr.reshape(-1, Xtr.shape[-1]); Yf = Ytr.reshape(-1, 2); Cf = Ctr.reshape(-1)
    W_local = [fit_ridge(Xf[Cf == k], Yf[Cf == k], args.ridge) for k in range(K)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)

    # Test trajectories with drift: second half uses post-drift dynamics.
    # Re-simulate test trajectories with context switching and a drift at mid-horizon.
    g = torch.Generator(); g.manual_seed(args.seed + 33)
    (A0, B0, b0), (A1, B1, b1) = make_dynamics(args.seed, K)
    half = args.horizon // 2
    test_X, test_Y, test_C = [], [], []
    for _ in range(args.test_episodes):
        seq = torch.randint(0, K, (args.horizon,), generator=g)
        x = torch.randn(2, generator=g) * 0.5
        xs, ys, cs = [], [], []
        for t in range(args.horizon):
            k = int(seq[t]); u = torch.randn(2, generator=g) * 0.5
            phi = torch.cat([x, u, torch.ones(1)])
            A, B, b = (A0, B0, b0) if t < half else (A1, B1, b1)
            x_next = A[k] @ x + B[k] @ u + b[k] + args.noise * torch.randn(2, generator=g)
            xs.append(phi); ys.append(x_next); cs.append(k)
            x = x_next
        test_X.append(torch.stack(xs)); test_Y.append(torch.stack(ys)); test_C.append(torch.tensor(cs))
    test_X = torch.stack(test_X); test_Y = torch.stack(test_Y); test_C = torch.stack(test_C)

    out = {"seed": args.seed, "config": vars(args).copy()}
    for name in ["frozen_local", "online_local", "frozen_shared", "online_shared"]:
        Wl = [w.clone() for w in W_local]
        Ws = W_shared.clone()
        pre, post = [], []
        for e in range(args.test_episodes):
            for t in range(args.horizon):
                k = int(test_C[e, t]); phi = test_X[e, t]; target = test_Y[e, t]
                if name in ["frozen_local", "online_local"]:
                    W = Wl[k]
                else:
                    W = Ws
                pred = W @ phi
                err = target - pred
                (pre if t < half else post).append((pred - target) ** 2)
                if name in ["online_local", "online_shared"]:
                    if name == "online_local":
                        Wl[k] = Wl[k] + args.eta * torch.outer(err, phi)
                    else:
                        Ws = Ws + args.eta * torch.outer(err, phi)
        out[name] = {
            "pre_drift_mse": float(sum(x.mean() for x in pre) / len(pre)),
            "post_drift_mse": float(sum(x.mean() for x in post) / len(post)),
        }
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k_modes", type=int, default=3)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=40)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--output", default="")
    return p


def main():
    args = build_parser().parse_args()
    result = run(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
