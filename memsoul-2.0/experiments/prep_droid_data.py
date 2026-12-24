"""Prepare a small real-robot vision/proprio/action cache from DROID droid_100.

Run with a Python environment that has TensorFlow + TensorFlow Datasets (e.g.
/home/x/Xcode/New-IL/.venv/bin/python).  Writes one compressed npz per episode:
  vision  (T, 64, 64, 3) uint8   exterior camera 1
  wrist   (T, 64, 64, 3) uint8   wrist camera
  proprio (T, 14) float32        cartesian(6)+gripper(1)+joint(7)
  action  (T, 7) float32
  task    string (language instruction, metadata only; not model input)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


def resize(img):
    img = tf.image.resize(img, (64, 64), method=tf.image.ResizeMethod.AREA)
    return tf.cast(img, tf.uint8).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="/home/x/Xcode/data/robot_rlds/DROID")
    p.add_argument("--out_dir", default="/home/x/Xcode/data/processed/droid_mini_64")
    p.add_argument("--max_episodes", type=int, default=100)
    p.add_argument("--include_wrist", action="store_true", default=True)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    builder = tfds.builder("droid_100", data_dir=args.data_dir)
    ds = builder.as_dataset(split="train", shuffle_files=False)
    manifest = []
    for i, ep in enumerate(ds.take(args.max_episodes)):
        vision, wrist, proprio, action, tasks = [], [], [], [], []
        for step in ep["steps"]:
            obs = step["observation"]
            vision.append(resize(obs["exterior_image_1_left"]))
            if args.include_wrist:
                wrist.append(resize(obs["wrist_image_left"]))
            proprio.append(np.concatenate([
                obs["cartesian_position"].numpy(),
                obs["gripper_position"].numpy(),
                obs["joint_position"].numpy(),
            ]).astype(np.float32))
            action.append(step["action"].numpy().astype(np.float32))
            tasks.append(step["language_instruction"].numpy().decode("utf-8"))
        task = max(set(tasks), key=tasks.count)
        path = out / f"episode_{i:04d}.npz"
        payload = {
            "vision": np.stack(vision, axis=0),
            "proprio": np.stack(proprio, axis=0),
            "action": np.stack(action, axis=0),
            "task": np.array(task),
        }
        if args.include_wrist:
            payload["wrist"] = np.stack(wrist, axis=0)
        np.savez_compressed(path, **payload)
        manifest.append({
            "index": i,
            "file": path.name,
            "length": len(vision),
            "task": task,
        })
        print(f"[{i+1}/{args.max_episodes}] {path.name} T={len(vision)} task={task!r}", flush=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", out, "episodes", len(manifest))


if __name__ == "__main__":
    main()
