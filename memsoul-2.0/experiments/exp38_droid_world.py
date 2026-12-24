"""E38: first real-robot smoke test on DROID.

Input: frozen ResNet18 features of exterior + wrist cameras, current proprio,
current action.  Target: next proprio (14-d).  Train: episodes 0-79; test:
80-99.  Compare persistence, frozen ridge, and per-episode online local
adaptation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_split(root, train_n=80, seed=0):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    Xs, Ys, eps = [], [], []
    for row in manifest:
        d = np.load(root / row["file"])
        v = d["vision_feat"]; w = d["wrist_feat"]
        p = d["proprio"]; a = d["action"]
        x = np.concatenate([v, w, p, a, np.ones((len(p), 1), np.float32)], axis=1)
        Xs.append(x[:-1].astype(np.float32)); Ys.append(p[1:].astype(np.float32))
        eps.append(row)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eps))
    train = [(Xs[i], Ys[i], eps[i]) for i in order[:train_n]]
    test = [(Xs[i], Ys[i], eps[i]) for i in order[train_n:]]
    return train, test


def stack(parts):
    X = np.concatenate([p[0] for p in parts], axis=0)
    Y = np.concatenate([p[1] for p in parts], axis=0)
    return torch.from_numpy(X), torch.from_numpy(Y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/x/Xcode/data/processed/droid_mini_64_resnet")
    p.add_argument("--train_n", type=int, default=80)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop_vision", action="store_true", default=False)
    args = p.parse_args()
    train, test = load_split(args.root, args.train_n, args.seed)
    Xtr_full, Ytr = stack(train)
    Xte_full = torch.from_numpy(np.concatenate([p[0] for p in test], axis=0))
    Yte = torch.from_numpy(np.concatenate([p[1] for p in test], axis=0))
    persist = Xte_full[:, 1024:1038]
    if args.drop_vision:
        Xtr = Xtr_full[:, 1024:]
        Xte = Xte_full[:, 1024:]
    else:
        Xtr = Xtr_full
        Xte = Xte_full
    # standardize features using train stats; intercept stays last
    mu = Xtr[:, :-1].mean(0, keepdim=True)
    sd = Xtr[:, :-1].std(0, keepdim=True) + 1e-6
    Xtrs = torch.cat([(Xtr[:, :-1] - mu) / sd, Xtr[:, -1:]], dim=1)
    Xtes = torch.cat([(Xte[:, :-1] - mu) / sd, Xte[:, -1:]], dim=1)

    # frozen ridge
    XtX = Xtrs.T @ Xtrs + args.ridge * torch.eye(Xtrs.shape[1])
    W = torch.linalg.solve(XtX, Xtrs.T @ Ytr).T  # (14, D)
    frozen_pred = Xtes @ W.T
    frozen_mse = ((frozen_pred - Yte) ** 2).mean().item()

    # persistence: next proprio = current proprio
    persist_mse = ((persist - Yte) ** 2).mean().item()

    # per-episode online local adaptation
    online_preds = []
    for x, y, _row in test:
        x = torch.from_numpy(x); y = torch.from_numpy(y)
        if args.drop_vision:
            x = x[:, 1024:]
        xs = torch.cat([(x[:, :-1] - mu) / sd, x[:, -1:]], dim=1)
        Wl = W.clone()
        preds = []
        for t in range(len(xs)):
            pred = Wl @ xs[t]
            err = y[t] - pred
            preds.append(pred)
            Wl = Wl + args.eta * torch.outer(err, xs[t])
        online_preds.append(torch.stack(preds))
    online_pred = torch.cat(online_preds, dim=0)
    online_mse = ((online_pred - Yte) ** 2).mean().item()

    out = {
        "n_train_episodes": len(train), "n_test_episodes": len(test),
        "n_train_steps": int(len(Xtr)), "n_test_steps": int(len(Xte)),
        "feature_dim": int(Xtr.shape[1]),
        "persistence_mse": persist_mse,
        "frozen_ridge_mse": frozen_mse,
        "online_local_mse": online_mse,
        "eta": args.eta, "ridge": args.ridge,
        "seed": args.seed,
        "use_vision": not args.drop_vision,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
