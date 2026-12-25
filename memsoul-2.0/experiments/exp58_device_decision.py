"""E58: automatic CPU/GPU time estimation and selection.

Representative task: E44 standard Tiny Transformer on the hidden-context
switching task (80 train episodes, horizon 40, 500 epochs, 5 validation
passes).  The probe measures a short run, extrapolates; after an actual run we
record actual/estimated calibration factors.

This is a timing/benchmark experiment, not a change to the E44 algorithm.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from device_auto import CandidateEstimate, choose_candidate, load_calibration, save_calibration, save_report
from exp44_transformer_ladder import TinyTransformer, make_data


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(device, compile_mode=None):
    m = TinyTransformer(40, 32, 4, 2, "standard", 8).to(device)
    if compile_mode:
        m = torch.compile(m, mode=compile_mode)
    return m


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def one_step(model, opt, X, Y, device, amp):
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss = ((model(X) - Y) ** 2).mean()
    loss.backward()
    opt.step()


def bench_probe(device, X, Y, Xv, Yv, compile_mode, amp, name, probe_epochs=20, val_runs=5):
    """Short fixed-shape probe: first epoch, steady-state, validation."""
    X, Y, Xv, Yv = X.to(device), Y.to(device), Xv.to(device), Yv.to(device)
    set_seed(0)
    model = make_model(device, compile_mode)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sync(device)
    t = time.perf_counter()
    one_step(model, opt, X, Y, device, amp)
    sync(device)
    first = time.perf_counter() - t
    sync(device)
    t = time.perf_counter()
    for _ in range(probe_epochs):
        one_step(model, opt, X, Y, device, amp)
    sync(device)
    steady = (time.perf_counter() - t) / probe_epochs
    sync(device)
    t = time.perf_counter()
    with torch.no_grad():
        for _ in range(val_runs):
            _ = model(Xv)
    sync(device)
    val_per = (time.perf_counter() - t) / val_runs
    return CandidateEstimate(
        name=name,
        device=str(device),
        first_epoch_s=first,
        steady_epoch_s=steady,
        validation_s=val_per,
        notes=f"compile={compile_mode or 'none'}, amp={amp}, full-batch",
    )


def bench_actual(device, X, Y, Xv, Yv, compile_mode, amp, epochs, val_runs):
    """Run the actual full training budget; includes setup/compile."""
    X, Y, Xv, Yv = X.to(device), Y.to(device), Xv.to(device), Yv.to(device)
    set_seed(0)
    model = make_model(device, compile_mode)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(epochs):
        one_step(model, opt, X, Y, device, amp)
    sync(device)
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(val_runs):
            _ = model(Xv)
    sync(device)
    val_s = time.perf_counter() - t1
    return train_s, val_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--val_runs", type=int, default=5)
    p.add_argument("--probe_epochs", type=int, default=20)
    args = p.parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")
    # Data prep timing (train + validation; no test data used).
    t = time.perf_counter()
    Xtr, Ytr, _ = make_data(args.seed + 11, 80, 40, 0.05)
    Xv, Yv, _ = make_data(args.seed + 55, 20, 40, 0.05)
    data_prep_s = time.perf_counter() - t
    Xtr, Ytr, Xv, Yv = Xtr.to(device), Ytr.to(device), Xv.to(device), Yv.to(device)
    threads = torch.get_num_threads()
    candidates = []
    probe_rows = []
    configs = [
        ("cpu_default_threads", "cpu", None, False),
        ("cuda_eager_fullbatch", "cuda", None, False),
        ("cuda_compile_reduce_overhead", "cuda", "reduce-overhead", False),
        ("cuda_compile_reduce_overhead_amp", "cuda", "reduce-overhead", True),
    ]
    if not torch.cuda.is_available():
        configs = configs[:1]
    for name, dev, compile_mode, amp in configs:
        d = torch.device(dev)
        try:
            c = bench_probe(d, Xtr, Ytr, Xv, Yv, compile_mode, amp, name, args.probe_epochs, args.val_runs)
        except Exception as e:
            probe_rows.append({"name": name, "error": repr(e)})
            continue
        candidates.append(c)
        probe_rows.append({
            "name": name, "first_epoch_s": c.first_epoch_s,
            "steady_epoch_s": c.steady_epoch_s, "validation_s": c.validation_s,
            "notes": c.notes,
        })
    outdir = ROOT / "experiments" / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    calib_path = outdir / "device_calibration.json"
    existing = load_calibration(calib_path)
    best_raw, info_raw = choose_candidate(candidates, data_prep_s, args.epochs, args.val_runs)
    best, info = choose_candidate(candidates, data_prep_s, args.epochs, args.val_runs, existing)
    # Actual timing for all successful candidates, used only for calibration.
    actuals = {}
    for name, dev, compile_mode, amp in configs:
        if name not in {c.name for c in candidates}:
            continue
        try:
            d = torch.device(dev)
            train_s, val_s = bench_actual(d, Xtr, Ytr, Xv, Yv, compile_mode, amp, args.epochs, args.val_runs)
            actuals[name] = {"train_s": train_s, "validation_s": val_s, "total_with_data_s": train_s + val_s + data_prep_s}
        except Exception as e:
            actuals[name] = {"error": repr(e)}
    factors = {}
    for c in candidates:
        if c.name in actuals and "error" not in actuals[c.name]:
            pred = c.predict(data_prep_s, args.epochs, args.val_runs)
            factors[c.name] = actuals[c.name]["total_with_data_s"] / pred
    posthoc_best, posthoc_info = choose_candidate(candidates, data_prep_s, args.epochs, args.val_runs, factors)
    report = {
        "seed": args.seed,
        "device_select_rule": "min calibrated prediction from probe",
        "data_prep_s": data_prep_s,
        "cpu_threads": threads,
        "epochs": args.epochs,
        "validation_runs": args.val_runs,
        "probe_epochs": args.probe_epochs,
        "probe": probe_rows,
        "raw_selection": info_raw,
        "selection": info,
        "posthoc_selection": posthoc_info,
        "actual": actuals,
        "calibration_factors": factors,
        "chosen_device": best.device,
        "chosen_name": best.name,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    save_report(outdir / "exp58_device_decision.json", report)
    save_calibration(outdir / "device_calibration.json", factors)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
