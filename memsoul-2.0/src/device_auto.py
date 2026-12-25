"""Device timing/cost estimator for Mem-soul 2.0.

The estimator is intentionally probe-based: run a short, fixed-shape
micro-benchmark for each candidate, extrapolate to the requested number of
epochs/validation passes, and choose the shortest.  Actual wall times can be
fed back as calibration factors and reused by later experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Iterable


@dataclass
class CandidateEstimate:
    name: str
    device: str
    first_epoch_s: float
    steady_epoch_s: float
    validation_s: float
    notes: str = ""

    def predict(self, data_prep_s: float, epochs: int, validation_runs: int) -> float:
        return (
            data_prep_s
            + self.first_epoch_s
            + max(epochs - 1, 0) * self.steady_epoch_s
            + validation_runs * self.validation_s
        )


def choose_candidate(
    candidates: Iterable[CandidateEstimate],
    data_prep_s: float,
    epochs: int,
    validation_runs: int,
    calibration: dict | None = None,
) -> tuple[CandidateEstimate, dict]:
    calibration = calibration or {}
    rows = []
    for c in candidates:
        raw = c.predict(data_prep_s, epochs, validation_runs)
        factor = float(calibration.get(c.name, 1.0))
        rows.append((c, raw, raw * factor, factor))
    best, raw, calibrated, factor = min(rows, key=lambda x: x[2])
    info = {
        "selected": best.name,
        "device": best.device,
        "raw_estimate_s": raw,
        "calibrated_estimate_s": calibrated,
        "calibration_factor": factor,
        "candidates": [
            {
                "name": c.name, "device": c.device,
                "raw_estimate_s": r, "calibration_factor": f,
                "calibrated_estimate_s": ce,
                "first_epoch_s": c.first_epoch_s,
                "steady_epoch_s": c.steady_epoch_s,
                "validation_s": c.validation_s,
                "notes": c.notes,
            }
            for c, r, ce, f in rows
        ],
    }
    return best, info


def load_calibration(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def save_calibration(path: str | Path, factors: dict) -> None:
    Path(path).write_text(json.dumps(factors, ensure_ascii=False, indent=2), encoding="utf-8")


def save_report(path: str | Path, report: dict) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
