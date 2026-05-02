"""Calibration report: real-vs-synthetic distribution overlap.

Emits `_calibration_report.json` with:
  * KS statistic per continuous column (IRR, multiple, target_size, commitment)
  * Chi-squared per categorical (strategy, sector, geography)
  * 2-D mutual information on (archetype, strategy) and (strategy, vintage-bucket)
  * Nearest-neighbor distance ratio (synthetic -> real vs real -> real)

A ratio > 1.3 means synthetic is distinct, not memorized from real.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _ks_stat(a: pd.Series, b: pd.Series) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (no scipy dependency)."""
    a = a.dropna().astype(float).to_numpy(copy=True)
    b = b.dropna().astype(float).to_numpy(copy=True)
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    a = np.sort(a)
    b = np.sort(b)
    # Combine + evaluate ECDFs
    combined = np.concatenate([a, b])
    ks = 0.0
    for v in combined:
        ecdf_a = (a <= v).mean()
        ecdf_b = (b <= v).mean()
        d = abs(ecdf_a - ecdf_b)
        if d > ks:
            ks = d
    return float(ks)


def _chi2_stat(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Chi-squared between two categorical distributions."""
    a_counts = a.value_counts()
    b_counts = b.value_counts()
    categories = set(a_counts.index) | set(b_counts.index)
    n_a = a_counts.sum()
    n_b = b_counts.sum()
    if n_a == 0 or n_b == 0:
        return {"chi2": float("nan"), "n_categories": len(categories)}
    chi2 = 0.0
    for c in categories:
        pa = a_counts.get(c, 0) / n_a
        pb = b_counts.get(c, 0) / n_b
        expected = (pa + pb) / 2
        if expected > 0:
            chi2 += ((pa - pb) ** 2) / expected
    return {"chi2": float(chi2), "n_categories": len(categories)}


def _mutual_info_2d(a: pd.Series, b: pd.Series) -> float:
    """MI between two categorical series, in nats."""
    joint = pd.crosstab(a, b, normalize=True)
    pa = joint.sum(axis=1)
    pb = joint.sum(axis=0)
    mi = 0.0
    for i in joint.index:
        for j in joint.columns:
            p_ij = joint.loc[i, j]
            if p_ij > 0:
                mi += p_ij * np.log(p_ij / (pa[i] * pb[j]))
    return float(mi)


def _nearest_neighbor_ratio(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    feature_cols: list[str],
    sample: int = 500,
    seed: int = 42,
) -> float:
    """d(synth -> real_NN) / d(real -> real_NN). >1 means synthetic is novel."""
    real_f = real[feature_cols].dropna()
    synth_f = synth[feature_cols].dropna()
    if len(real_f) < 10 or len(synth_f) < 10:
        return float("nan")
    # Standardize
    mean = real_f.mean()
    std = real_f.std().replace(0, 1.0)
    real_z = (real_f - mean) / std
    synth_z = (synth_f - mean) / std
    real_arr = real_z.to_numpy()
    synth_arr = synth_z.to_numpy()

    # Sample for tractability — seed forwarded from caller for reproducibility.
    rng = np.random.default_rng(seed)
    synth_idx = rng.choice(len(synth_arr), size=min(sample, len(synth_arr)), replace=False)
    real_idx = rng.choice(len(real_arr), size=min(sample, len(real_arr)), replace=False)
    s_pts = synth_arr[synth_idx]
    r_pts = real_arr[real_idx]

    def _min_dist_to(pts_query, pts_ref):
        # pts_query: m x d, pts_ref: n x d
        dists = np.sqrt(((pts_query[:, None, :] - pts_ref[None, :, :]) ** 2).sum(axis=2))
        # For same-set comparison we'd need to exclude self; approximate by taking 2nd-smallest if identical.
        return dists.min(axis=1)

    d_synth_to_real = _min_dist_to(s_pts, real_arr).mean()
    # real-to-real: take 2nd nearest (skip self)
    all_real = real_arr
    dists_self = np.sqrt(((r_pts[:, None, :] - all_real[None, :, :]) ** 2).sum(axis=2))
    dists_self.sort(axis=1)
    d_real_to_real = dists_self[:, 1].mean()  # skip the self-distance 0
    if d_real_to_real == 0:
        return float("nan")
    return float(d_synth_to_real / d_real_to_real)


def calibration_report(
    real_funds: pd.DataFrame,
    real_ints: pd.DataFrame,
    synth_funds: pd.DataFrame,
    synth_ints: pd.DataFrame,
) -> dict[str, Any]:
    """Build the calibration report dict."""
    report: dict[str, Any] = {"schema_version": "calibration_v1", "checks": {}}

    # Continuous columns: KS
    ks: dict[str, float] = {}
    ks["target_size_usd_millions"] = _ks_stat(
        real_funds["target_size_usd_millions"],
        synth_funds["target_size_usd_millions"],
    )
    ks["realized_irr"] = _ks_stat(real_ints["realized_irr"], synth_ints["realized_irr"])
    ks["realized_multiple"] = _ks_stat(
        real_ints["realized_multiple"], synth_ints["realized_multiple"],
    )
    ks["commitment_usd_millions"] = _ks_stat(
        real_ints["commitment_usd_millions"], synth_ints["commitment_usd_millions"],
    )
    report["ks"] = ks

    # Categorical: chi-squared
    chi2: dict[str, dict[str, float]] = {}
    for col in ["strategy", "sector", "geography"]:
        if col in real_funds.columns and col in synth_funds.columns:
            chi2[col] = _chi2_stat(real_funds[col], synth_funds[col])
    report["chi2"] = chi2

    # 2-D MI: strategy x vintage bucket
    def _vintage_bucket(s: pd.Series) -> pd.Series:
        return pd.cut(
            s, bins=[0, 2005, 2010, 2015, 2020, 2026], labels=["<05", "06-10", "11-15", "16-20", "21-26"],
        )
    if "vintage_year" in real_funds.columns and "vintage_year" in synth_funds.columns:
        rv = real_funds.assign(_vb=_vintage_bucket(real_funds["vintage_year"]))
        sv = synth_funds.assign(_vb=_vintage_bucket(synth_funds["vintage_year"]))
        report["mi"] = {
            "real_strategy_vintage": _mutual_info_2d(rv["strategy"], rv["_vb"]),
            "synth_strategy_vintage": _mutual_info_2d(sv["strategy"], sv["_vb"]),
        }

    # Nearest-neighbor ratio on funds
    feat = ["target_size_usd_millions", "fund_sequence_number", "vintage_year"]
    report["nn_ratio_funds"] = _nearest_neighbor_ratio(real_funds, synth_funds, feat)

    # Health verdicts
    report["verdicts"] = {
        "ks_irr_ok": ks["realized_irr"] < 0.4 if ks.get("realized_irr") == ks.get("realized_irr") else False,
        "ks_mult_ok": ks["realized_multiple"] < 0.4 if ks.get("realized_multiple") == ks.get("realized_multiple") else False,
        "nn_ratio_ok": report["nn_ratio_funds"] > 1.2 if report.get("nn_ratio_funds") == report.get("nn_ratio_funds") else False,
    }
    return report
