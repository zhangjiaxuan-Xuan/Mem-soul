"""Prepare fixed log-mel features for ESC-50 clips.

Output one npz per clip:
  mel  (T, 64) float16   log-mel frames, 16 kHz, hop=256, n_mels=64
  label int
  fold int
  filename string
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torchaudio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/x/Xcode/data/esc50/ESC-50-master")
    p.add_argument("--out_dir", default="/home/x/Xcode/data/processed/esc50_mel")
    p.add_argument("--max_clips", type=int, default=2000)
    args = p.parse_args()
    root = Path(args.root); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "meta" / "esc50.csv", encoding="utf-8")))
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=256, n_mels=64,
    )
    manifest = []
    for i, row in enumerate(rows[:args.max_clips]):
        audio, sr = torchaudio.load(str(root / "audio" / row["filename"]))
        if audio.shape[0] > 1:
            audio = audio.mean(0, keepdim=True)
        if sr != 16000:
            audio = torchaudio.functional.resample(audio, sr, 16000)
        mel = transform(audio).squeeze(0).T  # (T, 64)
        mel = torch.log(mel + 1e-6).half().numpy()
        path = out / f"clip_{i:04d}.npz"
        np.savez_compressed(
            path, mel=mel, label=np.int64(row["target"]),
            fold=np.int64(row["fold"]), filename=np.array(row["filename"]),
        )
        manifest.append({"index": i, "file": path.name, "fold": int(row["fold"]),
                         "label": int(row["target"]), "filename": row["filename"],
                         "frames": int(mel.shape[0])})
        if i % 100 == 0:
            print(i, mel.shape, flush=True)
    (out / "manifest.json").write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")
    print("wrote", out, len(manifest))


if __name__ == "__main__":
    main()
