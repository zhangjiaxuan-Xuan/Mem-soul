"""Extract frozen ResNet18 features for the DROID cache.

Run with Emu3p5 (torch/torchvision).  Fixed external representation: ImageNet
ResNet18 average-pool features (512-d), no fine-tuning.  Saves:
  vision_feat, wrist_feat, proprio, action, task
per episode under --out_dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="/home/x/Xcode/data/processed/droid_mini_64")
    p.add_argument("--out_dir", default="/home/x/Xcode/data/processed/droid_mini_64_resnet")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()
    inp = Path(args.in_dir); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inp / "manifest.json").read_text(encoding="utf-8"))
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    for row in manifest:
        d = np.load(inp / row["file"])
        payload = {
            "proprio": d["proprio"], "action": d["action"], "task": d["task"],
        }
        for key, src in [("vision_feat", "vision"), ("wrist_feat", "wrist")]:
            if src not in d:
                continue
            arr = torch.from_numpy(d[src]).float().permute(0, 3, 1, 2) / 255.0
            feats = []
            with torch.no_grad():
                for i in range(0, arr.shape[0], args.batch):
                    x = arr[i:i + args.batch]
                    x = F.interpolate(x, size=(args.size, args.size), mode="bilinear", align_corners=False)
                    x = (x - mean) / std
                    feats.append(model(x).numpy())
            payload[key] = np.concatenate(feats, axis=0)
        np.savez_compressed(out / row["file"], **payload)
        print(f"{row['file']} T={len(d['action'])}", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
