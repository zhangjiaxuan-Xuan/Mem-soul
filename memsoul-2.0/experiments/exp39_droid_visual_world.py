"""E39: real-robot visual world modeling on DROID.

Input: frozen ResNet18 features of current exterior+wrist frames, current
proprio, current action.  Target: next exterior ResNet18 feature (512-d).
Compare persistence, frozen ridge, and per-episode online local adaptation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_split(root, train_n=80, seed=0, horizon=1, delta=False):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(manifest))
    train, test = [], []
    for idx in order:
        row = manifest[idx]
        d = np.load(root / row["file"])
        v = d["vision_feat"]; w = d["wrist_feat"]
        p = d["proprio"]; a = d["action"]
        x = np.concatenate([v, w, p, a, np.ones((len(p), 1), np.float32)], axis=1)
        n = len(x) - horizon
        if n <= 0:
            continue
        if delta:
            y = (v[horizon:] - v[:n]).astype(np.float32)
            persist = np.zeros_like(y)
        else:
            y = v[horizon:].astype(np.float32)
            persist = v[:n].astype(np.float32)
        item = (x[:n].astype(np.float32), y, persist, row)
        (train if len(train) < train_n else test).append(item)
    return train, test


def stack(parts):
    X = torch.from_numpy(np.concatenate([p[0] for p in parts], axis=0))
    Y = torch.from_numpy(np.concatenate([p[1] for p in parts], axis=0))
    return X, Y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/x/Xcode/data/processed/droid_mini_64_resnet")
    p.add_argument("--train_n", type=int, default=80)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop_vision", action="store_true", default=False)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--delta", action="store_true", default=False)
    args = p.parse_args()
    train, test = load_split(args.root, args.train_n, args.seed, args.horizon, args.delta)
    Xtr_full, Ytr = stack(train)
    Xte_full = torch.from_numpy(np.concatenate([p[0] for p in test], axis=0))
    Yte = torch.from_numpy(np.concatenate([p[1] for p in test], axis=0))
    persist = torch.from_numpy(np.concatenate([p[2] for p in test], axis=0))
    if args.drop_vision:
        Xtr = Xtr_full[:, 1024:]; Xte = Xte_full[:, 1024:]
    else:
        Xtr = Xtr_full; Xte = Xte_full
    mu = Xtr[:, :-1].mean(0, keepdim=True)
    sd = Xtr[:, :-1].std(0, keepdim=True) + 1e-6
    Xtrs = torch.cat([(Xtr[:, :-1] - mu) / sd, Xtr[:, -1:]], dim=1)
    Xtes = torch.cat([(Xte[:, :-1] - mu) / sd, Xte[:, -1:]], dim=1)

    XtX = Xtrs.T @ Xtrs + args.ridge * torch.eye(Xtrs.shape[1])
    W = torch.linalg.solve(XtX, Xtrs.T @ Ytr).T
    frozen_mse = ((Xtes @ W.T - Yte) ** 2).mean().item()
    persist_mse = ((persist - Yte) ** 2).mean().item()

    online_preds = []
    for x, y, _persist, _row in test:
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        if args.drop_vision:
            x = x[:, 1024:]
        xs = torch.cat([(x[:, :-1] - mu) / sd, x[:, -1:]], dim=1)
        Wl = W.clone(); preds = []
        for t in range(len(xs)):
            pred = Wl @ xs[t]
            preds.append(pred)
            Wl = Wl + args.eta * torch.outer(y[t] - pred, xs[t])
        online_preds.append(torch.stack(preds))
    online_mse = ((torch.cat(online_preds, dim=0) - Yte) ** 2).mean().item()
    print(json.dumps({
        "n_train_episodes": len(train), "n_test_episodes": len(test),
        "n_train_steps": int(len(Xtr)), "n_test_steps": int(len(Xte)),
        "feature_dim": int(Xtr.shape[1]), "target_dim": int(Ytr.shape[1]),
        "persistence_mse": persist_mse, "frozen_ridge_mse": frozen_mse,
        "online_local_mse": online_mse, "eta": args.eta, "ridge": args.ridge,
        "seed": args.seed, "use_vision": not args.drop_vision,
        "horizon": args.horizon, "delta": args.delta,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
