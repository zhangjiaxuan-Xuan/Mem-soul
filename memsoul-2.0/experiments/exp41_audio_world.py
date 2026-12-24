"""E41: ESC-50 audio world-model smoke test.

Input: current log-mel frame (64-d); target: next frame (or future delta).
Compare persistence, frozen ridge, per-clip online local adaptation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_split(root, train_n=1600, seed=0, horizon=1, delta=False):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(manifest))
    train, test = [], []
    for idx in order:
        row = manifest[idx]
        d = np.load(root / row["file"])
        mel = d["mel"].astype(np.float32)
        n = len(mel) - horizon
        if n <= 0:
            continue
        if delta:
            y = mel[horizon:] - mel[:n]
            persist = np.zeros_like(y)
        else:
            y = mel[horizon:]
            persist = mel[:n]
        item = (mel[:n], y, persist, row)
        (train if len(train) < train_n else test).append(item)
    return train, test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/x/Xcode/data/processed/esc50_mel")
    p.add_argument("--train_n", type=int, default=1600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=1e-4)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--delta", action="store_true", default=False)
    args = p.parse_args()
    train, test = load_split(args.root, args.train_n, args.seed, args.horizon, args.delta)
    Xtr = torch.from_numpy(np.concatenate([p[0] for p in train], 0))
    Ytr = torch.from_numpy(np.concatenate([p[1] for p in train], 0))
    Xte = torch.from_numpy(np.concatenate([p[0] for p in test], 0))
    Yte = torch.from_numpy(np.concatenate([p[1] for p in test], 0))
    P = torch.from_numpy(np.concatenate([p[2] for p in test], 0))
    Xtr = torch.cat([Xtr, torch.ones((len(Xtr), 1))], dim=1)
    Xte = torch.cat([Xte, torch.ones((len(Xte), 1))], dim=1)
    mu = Xtr[:, :-1].mean(0, keepdim=True); sd = Xtr[:, :-1].std(0, keepdim=True) + 1e-6
    sd = torch.where(sd < 1e-3, torch.ones_like(sd), sd)
    Xtrs = torch.cat([(Xtr[:, :-1] - mu) / sd, Xtr[:, -1:]], dim=1)
    Xtes = torch.cat([(Xte[:, :-1] - mu) / sd, Xte[:, -1:]], dim=1)
    W = torch.linalg.solve(Xtrs.T @ Xtrs + args.ridge * torch.eye(Xtrs.shape[1]), Xtrs.T @ Ytr).T
    frozen = ((Xtes @ W.T - Yte) ** 2).mean().item()
    persistence = ((P - Yte) ** 2).mean().item()
    online = []
    for x, y, _p, _row in test:
        x = torch.from_numpy(x); y = torch.from_numpy(y)
        xs = torch.cat([(x - mu) / sd, torch.ones((len(x), 1))], dim=1)
        Wl = W.clone(); preds = []
        for t in range(len(xs)):
            pred = Wl @ xs[t]
            preds.append(pred)
            Wl = Wl + args.eta * torch.outer(y[t] - pred, xs[t])
        online.append(torch.stack(preds))
    online_mse = ((torch.cat(online, 0) - Yte) ** 2).mean().item()
    print(json.dumps({
        "n_train_clips": len(train), "n_test_clips": len(test),
        "n_train_frames": int(len(Xtr)), "n_test_frames": int(len(Xte)),
        "feature_dim": int(Xtr.shape[1]), "target_dim": int(Ytr.shape[1]),
        "persistence_mse": persistence, "frozen_ridge_mse": frozen,
        "online_local_mse": online_mse, "eta": args.eta, "ridge": args.ridge,
        "seed": args.seed, "horizon": args.horizon, "delta": args.delta,
    }, indent=2))


if __name__ == "__main__":
    main()
