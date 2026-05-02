"""Regenerate PSI drift baselines from current {investors,funds,interactions}.csv.

Baselines live at `backend/data/<profile>/baselines/{investors,funds,interactions}.json`
and are consumed by `backend.monitoring.drift::check_drift` (wired to the
`/api/drift` endpoint). Each JSON captures per-numeric-column `.describe()`
quartile stats for the corresponding CSV at baseline time.

`build_dataset.py` writes them on its first run but doesn't touch them
afterwards, so any downstream mutation (dedup, enrichment merge) leaves
the baselines stale and `/api/drift` will flag every numeric column as
drifted on every request.

Run this after any of:
  - `merge_enrichments` that mutates funds.csv
  - `dedup_funds` collapsing LP/L.P./Limited Partnership variants
  - data-repair chores that shift row counts

Usage:
    python -m backend.data_pipeline.regen_psi_baselines --profile public
    python -m backend.data_pipeline.regen_psi_baselines --profile public --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


_TABLES = ("investors", "funds", "interactions")
_HIST_BUCKETS = 20


def _column_histogram(values: np.ndarray, n_buckets: int = _HIST_BUCKETS) -> dict:
    """Return a histogram-dict with bin edges + counts for a numeric column.

    The baseline's empirical histogram is persisted so downstream PSI
    checks can bin against the actual distribution rather than a Gaussian
    approximation — fixes spurious drift on discrete/bimodal columns
    (vintage_year, fund_id, commitment_usd_millions).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"edges": [], "counts": []}
    # Collapse constant columns to a single-bin jittered range so
    # downstream code doesn't hit zero-width bins.
    if float(values.std()) < 1e-12:
        v = float(values.mean())
        return {"edges": [v - 1e-6, v + 1e-6], "counts": [int(values.size)]}
    edges = np.linspace(values.min(), values.max(), n_buckets + 1)
    counts, _ = np.histogram(values, bins=edges)
    return {
        "edges": [float(e) for e in edges],
        "counts": [int(c) for c in counts],
    }


def _describe_with_hist(numeric: pd.DataFrame) -> dict[str, dict]:
    """describe()-dict per column augmented with _hist: {edges, counts}."""
    stats = numeric.describe().to_dict()
    for col in numeric.columns:
        col_stats = stats.get(col, {})
        col_stats["_hist"] = _column_histogram(numeric[col].dropna().to_numpy())
        stats[col] = col_stats
    return stats


def regen(profile_dir: Path) -> dict[str, dict]:
    """Write `baselines/{table}.json` for every CSV present. Returns
    `{table: before_after_row_counts}` for reporting."""
    baseline_dir = profile_dir / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for name in _TABLES:
        csv_path = profile_dir / f"{name}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        numeric = df.select_dtypes(include=[np.number])
        if numeric.empty:
            continue

        bjson = baseline_dir / f"{name}.json"
        prior_count: float | None = None
        if bjson.exists():
            try:
                prior = json.loads(bjson.read_text())
                first_col = next(iter(prior.values()))
                prior_count = float(first_col.get("count", 0))
            except (json.JSONDecodeError, StopIteration, TypeError):
                prior_count = None

        bjson.write_text(
            json.dumps(_describe_with_hist(numeric), indent=2, default=str),
            encoding="utf-8",
        )
        summary[name] = {
            "row_count": int(len(df)),
            "numeric_cols": list(numeric.columns),
            "prior_row_count": prior_count,
            "written_to": str(bjson.relative_to(profile_dir.parent.parent.parent))
                          if profile_dir.is_absolute() else str(bjson),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument(
        "--dry-run", action="store_true",
        help="preview the table summary without writing JSONs.",
    )
    args = ap.parse_args(argv)

    profile_dir = Path(args.data_root) / args.profile
    if not profile_dir.exists():
        print(f"missing {profile_dir}", file=sys.stderr)
        return 1

    if args.dry_run:
        summary: dict[str, dict] = {}
        for name in _TABLES:
            csv_path = profile_dir / f"{name}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                numeric = df.select_dtypes(include=[np.number])
                summary[name] = {
                    "row_count": int(len(df)),
                    "numeric_cols": list(numeric.columns),
                }
        print(json.dumps(summary, indent=2))
        return 0

    summary = regen(profile_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
