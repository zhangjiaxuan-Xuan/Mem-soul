"""Run independent seed jobs in parallel, each writing its own JSON result."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--outdir", default="experiments/results")
    p.add_argument("--prefix", required=True)
    p.add_argument("extra", nargs=argparse.REMAINDER)
    args = p.parse_args()
    extra = args.extra
    if extra and extra[0] == "--":
        extra = extra[1:]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def run(seed):
        cmd = [
            sys.executable, args.script, "--seed", str(seed),
            "--threads", str(args.threads), *extra,
        ]
        out = outdir / f"{args.prefix}_seed{seed}.json"
        err = outdir / f"{args.prefix}_seed{seed}.err"
        env = os.environ.copy()
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[k] = str(args.threads)
        with out.open("w") as fo, err.open("w") as fe:
            r = subprocess.run(cmd, stdout=fo, stderr=fe, env=env)
        return seed, r.returncode, str(out), str(err)

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for seed, code, out, err in ex.map(run, args.seeds):
            print(f"seed {seed}: exit={code} out={out} err={err}")
            results.append((seed, code))
    if any(code != 0 for _, code in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
