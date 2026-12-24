"""E40: nonlinear MLP baseline on DROID next-visual-feature prediction.

Frozen ResNet18 features + proprio + action -> next exterior feature.  This is
a baseline to see whether E39's failure is due to the linear model or the
representation/task.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def load(root, train_n, seed):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(manifest))
    train, test = [], []
    for idx in order:
        d = np.load(root / manifest[idx]["file"])
        v, w, p, a = d["vision_feat"], d["wrist_feat"], d["proprio"], d["action"]
        x = np.concatenate([v, w, p, a, np.ones((len(p), 1), np.float32)], axis=1)
        item = (x[:-1].astype(np.float32), v[1:].astype(np.float32), v[:-1].astype(np.float32))
        (train if len(train) < train_n else test).append(item)
    Xtr = torch.from_numpy(np.concatenate([i[0] for i in train], 0))
    Ytr = torch.from_numpy(np.concatenate([i[1] for i in train], 0))
    Xte = torch.from_numpy(np.concatenate([i[0] for i in test], 0))
    Yte = torch.from_numpy(np.concatenate([i[1] for i in test], 0))
    P = torch.from_numpy(np.concatenate([i[2] for i in test], 0))
    return Xtr, Ytr, Xte, Yte, P


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/x/Xcode/data/processed/droid_mini_64_resnet")
    p.add_argument("--train_n", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    Xtr, Ytr, Xte, Yte, P = load(args.root, args.train_n, args.seed)
    mu = Xtr[:, :-1].mean(0, keepdim=True); sd = Xtr[:, :-1].std(0, keepdim=True) + 1e-6
    Xtrs = torch.cat([(Xtr[:, :-1] - mu) / sd, Xtr[:, -1:]], 1)
    Xtes = torch.cat([(Xte[:, :-1] - mu) / sd, Xte[:, -1:]], 1)
    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], args.hidden), nn.ReLU(),
        nn.Linear(args.hidden, args.hidden), nn.ReLU(),
        nn.Linear(args.hidden, Ytr.shape[1]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtrs))
        total = 0.0
        for i in range(0, len(Xtrs), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = ((model(Xtrs[idx]) - Ytr[idx]) ** 2).mean()
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep} train_mse {total/len(Xtrs):.5f}", file=sys.stderr, flush=True)
    with torch.no_grad():
        pred = model(Xtes)
        mse = ((pred - Yte) ** 2).mean().item()
    persist = ((P - Yte) ** 2).mean().item()
    print(json.dumps({"mlp_mse": mse, "persistence_mse": persist, "seed": args.seed}, indent=2))


if __name__ == "__main__":
    main()
