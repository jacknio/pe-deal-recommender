"""Population Stability Index (PSI) drift check.

Compares the current Profile Contract v1 CSVs against the descriptive-stats
baselines produced by `build_dataset.py` (one JSON per table under
`backend/data/<profile>/baselines/`).

The baselines store pandas `describe()` output (count/mean/std/min/25%/50%/
75%/max) per numeric column. That's enough to synthesize a reference
distribution for PSI — we draw 1k samples from a normal approximated to
the baseline's mean/std and compare via quantile binning.

This is deliberately a lightweight stub. A production drift monitor would
persist the full empirical distribution (e.g., per-column histograms) and
bin the current sample against those bin edges directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_DEFAULT_THRESHOLD = 0.25


def psi(
    baseline: np.ndarray, current: np.ndarray, n_buckets: int = 10,
) -> float:
    """Population Stability Index using quantile bins on the baseline.

    Uses additive smoothing (eps) so an empty bucket doesn't blow up to inf.
    Returns 0.0 when either input is empty or degenerate.
    """
    baseline = np.asarray(baseline, dtype=float)
    current = np.asarray(current, dtype=float)
    baseline = baseline[np.isfinite(baseline)]
    current = current[np.isfinite(current)]
    if len(baseline) == 0 or len(current) == 0:
        return 0.0
    # Edges from the baseline's quantiles. If the baseline is constant, fall
    # back to a small jitter so we still get edges.
    if baseline.std() < 1e-12:
        edges = np.linspace(baseline.min() - 1e-6, baseline.max() + 1e-6, n_buckets + 1)
    else:
        qs = np.linspace(0, 1, n_buckets + 1)
        edges = np.quantile(baseline, qs)
        edges = np.unique(edges)
        if len(edges) < 2:
            return 0.0
    b_hist, _ = np.histogram(baseline, bins=edges)
    c_hist, _ = np.histogram(current, bins=edges)
    return _psi_from_histograms(b_hist, c_hist)


def _psi_from_histograms(b_hist: np.ndarray, c_hist: np.ndarray) -> float:
    """Compute PSI from two histograms sharing bin edges. Additive smoothing
    (eps) prevents log(0) on empty buckets."""
    b_hist = np.asarray(b_hist, dtype=float)
    c_hist = np.asarray(c_hist, dtype=float)
    eps = 1e-6
    b_prop = (b_hist + eps) / (b_hist.sum() + eps * len(b_hist))
    c_prop = (c_hist + eps) / (c_hist.sum() + eps * len(c_hist))
    return float(np.sum((c_prop - b_prop) * np.log(c_prop / b_prop)))


def psi_from_baseline_hist(
    baseline_hist: dict, current: np.ndarray,
) -> float:
    """PSI where the baseline is a persisted histogram {edges, counts} and
    the current sample is a fresh numpy array. Bins the current sample
    using the baseline's edges so the distributions share bin definitions.
    """
    edges = np.asarray(baseline_hist.get("edges") or [], dtype=float)
    b_counts = np.asarray(baseline_hist.get("counts") or [], dtype=float)
    current = np.asarray(current, dtype=float)
    current = current[np.isfinite(current)]
    if len(edges) < 2 or len(b_counts) == 0 or current.size == 0:
        return 0.0
    if b_counts.sum() <= 0:
        return 0.0
    # Expand edges by a tiny epsilon on both sides so current values that
    # fall outside the baseline range still land in the first/last bin
    # rather than getting dropped by np.histogram's right-open semantics.
    expanded = edges.copy()
    expanded[0] = min(edges[0], float(current.min())) - 1e-9
    expanded[-1] = max(edges[-1], float(current.max())) + 1e-9
    c_counts, _ = np.histogram(current, bins=expanded)
    return _psi_from_histograms(b_counts, c_counts)


def _approx_baseline_sample(stats: dict[str, float], n: int = 1000) -> np.ndarray:
    """Approximate a reference distribution from describe()-style stats.

    This is a stand-in for the full histograms we don't persist today.
    If std is zero the column is effectively constant; return a small
    jittered sample so bin-edge code doesn't choke.
    """
    mean = float(stats.get("mean", 0.0) or 0.0)
    std = float(stats.get("std", 0.0) or 0.0)
    if std <= 0:
        return np.full(n, mean) + np.random.default_rng(42).normal(0, 1e-6, n)
    rng = np.random.default_rng(42)
    return rng.normal(mean, std, n)


def check_drift(
    profile: str, threshold: float = _DEFAULT_THRESHOLD,
    data_root: Path = Path("backend/data"),
) -> dict[str, Any]:
    """Scan each profile CSV column, compute PSI against its baseline, and
    return a structured report. Only includes columns where PSI crosses
    `threshold` — smaller values collapse into `.checked`."""
    profile_dir = data_root / profile
    baseline_dir = profile_dir / "baselines"
    if not baseline_dir.exists():
        return {"profile": profile, "error": "no baselines directory",
                "baseline_dir": str(baseline_dir)}

    report: dict[str, Any] = {
        "profile": profile, "threshold": threshold,
        "drifted": {}, "checked": 0,
    }

    for table in ("investors", "funds", "interactions"):
        baseline_path = baseline_dir / f"{table}.json"
        csv_path = profile_dir / f"{table}.csv"
        if not (baseline_path.exists() and csv_path.exists()):
            continue
        baseline = json.loads(baseline_path.read_text())
        current = pd.read_csv(csv_path).select_dtypes(include=[np.number])
        for col in current.columns:
            stats = baseline.get(col)
            if not isinstance(stats, dict) or "mean" not in stats:
                continue
            current_values = current[col].dropna().to_numpy()
            if current_values.size < 30:
                continue
            # Skip columns whose baseline is constant (std≈0) AND whose
            # current distribution is also constant near the baseline mean —
            # these generate spurious PSI from the Gaussian approximation.
            baseline_std = float(stats.get("std", 0.0) or 0.0)
            if baseline_std <= 1e-9 and np.std(current_values) <= 1e-9:
                report["checked"] += 1
                continue
            # Prefer the persisted empirical histogram (new path) — Gaussian
            # fallback kicks in only when baselines predate the histogram
            # schema.
            hist = stats.get("_hist")
            if isinstance(hist, dict) and hist.get("edges") and hist.get("counts"):
                p = psi_from_baseline_hist(hist, current_values)
            else:
                ref_sample = _approx_baseline_sample(stats)
                p = psi(ref_sample, current_values)
            report["checked"] += 1
            if p > threshold:
                report["drifted"].setdefault(table, {})[col] = {
                    "psi": round(p, 4), "threshold": threshold,
                }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--threshold", type=float, default=_DEFAULT_THRESHOLD)
    args = ap.parse_args()
    print(json.dumps(check_drift(args.profile, args.threshold), indent=2))


if __name__ == "__main__":
    main()
