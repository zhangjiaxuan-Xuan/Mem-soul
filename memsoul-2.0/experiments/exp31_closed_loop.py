"""E31: closed-loop control with the continuous activation core.

A linear world model is used online to choose actions that drive the state to
zero.  True dynamics are unknown to the model; context is revealed only by a
one-hot cue at the start of each segment; the model uses fast trace for the
context and optional online local updates to its experts.  Mid-episode drift
changes the true dynamics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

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
    A0 = [0.9 * rotation(a) for a in angles]
    B0 = [torch.randn(2, 2, generator=g) * 0.15 + 0.25 * torch.eye(2) for _ in range(k_modes)]
    b0 = [torch.randn(2, generator=g) * 0.05 for _ in range(k_modes)]
    A1 = [0.85 * rotation(a + 0.5) for a in angles]
    B1 = [torch.randn(2, 2, generator=g) * 0.15 + 0.25 * torch.eye(2) for _ in range(k_modes)]
    b1 = [torch.randn(2, generator=g) * 0.05 for _ in range(k_modes)]
    return (A0, B0, b0), (A1, B1, b1)


def simulate_open(A, B, b, horizon, noise, g, seg=5):
    x = torch.randn(2, generator=g) * 0.5
    X, Y, C, K = [], [], [], []
    for t in range(horizon):
        k = (t // seg) % len(A)
        u = torch.randn(2, generator=g) * 0.5
        phi = torch.cat([x, u, torch.ones(1)])
        x_next = A[k] @ x + B[k] @ u + b[k] + noise * torch.randn(2, generator=g)
        cue = torch.zeros(len(A)); cue[k] = 1.0 if t % seg == 0 else 0.0
        X.append(phi); Y.append(x_next); C.append(cue); K.append(k)
        x = x_next
    return torch.stack(X), torch.stack(Y), torch.stack(C), torch.tensor(K)


def make_train(seed, episodes, horizon, noise, seg=5):
    (A, B, b), _ = make_dynamics(seed, 3)
    g = torch.Generator(); g.manual_seed(seed + 100)
    X, Y, C, K = [], [], [], []
    for _ in range(episodes):
        x, y, c, k = simulate_open(A, B, b, horizon, noise, g, seg)
        X.append(x); Y.append(y); C.append(c); K.append(k)
    return torch.stack(X), torch.stack(Y), torch.stack(C), torch.stack(K), (A, B, b)


def fit_ridge(X, Y, ridge=1e-2):
    return torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1]), X.T @ Y).T


def train_gate(X, Y, C, W, epochs, lr):
    K = 3
    log_lam = torch.nn.Parameter(torch.tensor(math.log(0.9)))
    log_beta = torch.nn.Parameter(torch.tensor(math.log(5.0)))
    opt = torch.optim.Adam([log_lam, log_beta], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        lam = torch.sigmoid(log_lam); beta = F.softplus(log_beta)
        loss = 0.0
        for e in range(X.shape[0]):
            h = torch.zeros(K)
            for t in range(X.shape[1]):
                h = h * lam
                h = h * (1.0 - C[e, t]) + C[e, t]
                g = torch.softmax(beta * h, dim=0)
                pred = sum(g[k] * (W[k] @ X[e, t]) for k in range(K))
                loss = loss + ((pred - Y[e, t]) ** 2).mean()
        (loss / (X.shape[0] * X.shape[1])).backward(); opt.step()
    return torch.sigmoid(log_lam).detach(), F.softplus(log_beta).detach()


def controller(Ae, Be, be, x, action_reg=0.05):
    # one-step deadbeat-ish control to drive x_next to zero
    M = Be.T @ Be + action_reg * torch.eye(Be.shape[1])
    rhs = Be.T @ (Ae @ x + be)
    u = -torch.linalg.solve(M, rhs)
    return u.clamp(-2.0, 2.0)


def run(args):
    set_seed(args.seed)
    Xtr, Ytr, Ctr, Ktr, (A0, B0, b0) = make_train(args.seed + 11, args.train_episodes, args.horizon, args.noise)
    _, (A1, B1, b1) = make_dynamics(args.seed, 3)
    Xf = Xtr.reshape(-1, 5); Yf = Ytr.reshape(-1, 2); Kf = Ktr.reshape(-1)
    W = [fit_ridge(Xf[Kf == k], Yf[Kf == k], args.ridge) for k in range(3)]
    W_shared = fit_ridge(Xf, Yf, args.ridge)
    lam, beta = train_gate(Xtr, Ytr, Ctr, W, args.epochs, args.lr)
    out = {"seed": args.seed, "config": vars(args).copy(), "lambda": float(lam), "beta": float(beta)}
    names = ["oracle", "fast_frozen", "fast_local", "no_memory", "shared_online"]
    half = args.horizon // 2
    for name in names:
        Wl = [w.clone() for w in W]; Ws = W_shared.clone()
        pre, post, energy, final = [], [], [], []
        for e in range(args.test_episodes):
            x = torch.randn(2, generator=torch.Generator().manual_seed(args.seed + 1000 + e)) * 0.5
            h = torch.zeros(3)
            for t in range(args.horizon):
                k_t = (t // 5) % 3
                cue = torch.zeros(3); cue[k_t] = 1.0 if t % 5 == 0 else 0.0
                if name == "oracle":
                    g = torch.zeros(3); g[k_t] = 1.0
                elif name in ["fast_frozen", "fast_local"]:
                    h = h * lam
                    h = h * (1.0 - cue) + cue
                    g = torch.softmax(beta * h, dim=0)
                elif name == "no_memory":
                    g = cue if cue.sum() > 0 else torch.ones(3) / 3
                else:
                    g = torch.zeros(3); g[0] = 1.0
                # true dynamics for this step (drift after half)
                At, Bt, bt = (A0, B0, b0) if t < half else (A1, B1, b1)
                if name == "oracle":
                    u = controller(At[k_t], Bt[k_t], bt[k_t], x)
                elif name == "shared_online":
                    Ae = Ws[:, 0:2]; Be = Ws[:, 2:4]; be = Ws[:, 4]
                    u = controller(Ae, Be, be, x)
                else:
                    Ae = sum(g[k] * Wl[k][:, 0:2] for k in range(3))
                    Be = sum(g[k] * Wl[k][:, 2:4] for k in range(3))
                    be = sum(g[k] * Wl[k][:, 4] for k in range(3))
                    u = controller(Ae, Be, be, x)
                x_next = At[k_t] @ x + Bt[k_t] @ u + bt[k_t] + args.noise * torch.randn(2)
                (pre if t < half else post).append(x_next.pow(2).sum())
                energy.append(u.pow(2).sum())
                if t == args.horizon - 1:
                    final.append(x_next.pow(2).sum())
                phi = torch.cat([x, u, torch.ones(1)])
                err = x_next - (sum(g[k] * (Wl[k] @ phi) for k in range(3)) if name not in ["oracle", "shared_online"] else (Ws @ phi if name == "shared_online" else x_next))
                if name == "fast_local":
                    for k in range(3):
                        if g[k] > 0:
                            Wl[k] = Wl[k] + args.eta * g[k] * torch.outer(err, phi)
                elif name == "shared_online":
                    Ws = Ws + args.eta * torch.outer(err, phi)
                x = x_next
        out[name] = {
            "pre_state_cost": float(sum(pre) / len(pre)),
            "post_state_cost": float(sum(post) / len(post)),
            "action_energy": float(sum(energy) / len(energy)),
            "final_state_cost": float(sum(final) / len(final)),
        }
    return out


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=80)
    p.add_argument("--test_episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.05)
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
