"""Tests for PSI drift check + /api/drift endpoint."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.monitoring.drift import (
    _psi_from_histograms,
    check_drift,
    psi,
    psi_from_baseline_hist,
)
from web.app import app


def test_psi_identical_distributions_near_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    b = rng.normal(0, 1, 2000)
    p = psi(a, b, n_buckets=10)
    assert p < 0.1


def test_psi_shifted_distribution_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    b = rng.normal(3, 1, 2000)
    p = psi(a, b, n_buckets=10)
    assert p > 0.5


def test_psi_empty_inputs_return_zero():
    assert psi(np.array([]), np.array([1.0, 2.0])) == 0.0
    assert psi(np.array([1.0, 2.0]), np.array([])) == 0.0


def test_check_drift_missing_baselines(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    result = check_drift("empty", data_root=tmp_path)
    assert "error" in result


def test_check_drift_picks_up_shifts(tmp_path: Path):
    data_root = tmp_path
    profile_dir = data_root / "toy"
    profile_dir.mkdir()
    baseline_dir = profile_dir / "baselines"
    baseline_dir.mkdir()

    # Baseline says mean=0, std=1 for column "x"
    (baseline_dir / "funds.json").write_text(json.dumps({
        "x": {"count": 1000, "mean": 0.0, "std": 1.0,
              "min": -3.0, "25%": -0.67, "50%": 0.0, "75%": 0.67, "max": 3.0},
    }))
    # Current data has mean=5 → clear drift
    rng = np.random.default_rng(1)
    pd.DataFrame({"x": rng.normal(5.0, 1.0, 500)}).to_csv(profile_dir / "funds.csv", index=False)

    report = check_drift("toy", threshold=0.25, data_root=data_root)
    assert "funds" in report["drifted"]
    assert "x" in report["drifted"]["funds"]
    assert report["drifted"]["funds"]["x"]["psi"] > 0.25


def test_drift_endpoint_returns_payload():
    with TestClient(app) as client:
        resp = client.get("/api/drift")
        assert resp.status_code == 200
        body = resp.json()
        assert "profile" in body
        # Either we have baselines → report with "checked", or missing → error
        assert "checked" in body or "error" in body


# ---------------------------------------------------------------------------
# Histogram-backed PSI path (replaces the Gaussian approximation for
# columns whose baseline persists `_hist: {edges, counts}`).
# ---------------------------------------------------------------------------

class TestPsiFromHistograms:
    def test_identical_histograms_zero(self):
        h = np.array([10, 20, 30, 40])
        assert _psi_from_histograms(h, h) < 1e-3

    def test_shifted_distribution_nonzero(self):
        b = np.array([40, 30, 20, 10])
        c = np.array([10, 20, 30, 40])
        assert _psi_from_histograms(b, c) > 0.5

    def test_empty_buckets_smoothed(self):
        """An empty bucket on either side must not produce inf."""
        b = np.array([100, 0, 0, 100])
        c = np.array([0, 100, 100, 0])
        p = _psi_from_histograms(b, c)
        assert np.isfinite(p)
        assert p > 0


class TestPsiFromBaselineHist:
    def test_identical_distribution_zero_psi(self):
        rng = np.random.default_rng(0)
        values = rng.normal(100, 15, 500)
        edges = np.linspace(values.min(), values.max(), 21)
        counts, _ = np.histogram(values, bins=edges)
        baseline_hist = {"edges": edges.tolist(), "counts": counts.tolist()}
        assert psi_from_baseline_hist(baseline_hist, values) < 0.05

    def test_shifted_distribution_flags_drift(self):
        rng = np.random.default_rng(1)
        baseline_values = rng.normal(100, 15, 500)
        current_values = rng.normal(130, 15, 500)
        edges = np.linspace(baseline_values.min(), baseline_values.max(), 21)
        counts, _ = np.histogram(baseline_values, bins=edges)
        baseline_hist = {"edges": edges.tolist(), "counts": counts.tolist()}
        p = psi_from_baseline_hist(baseline_hist, current_values)
        assert p > 0.2

    def test_missing_edges_returns_zero(self):
        assert psi_from_baseline_hist({}, np.array([1.0, 2.0])) == 0.0
        assert psi_from_baseline_hist(
            {"edges": [0.0, 1.0]}, np.array([])
        ) == 0.0

    def test_zero_count_baseline_returns_zero(self):
        h = {"edges": [0.0, 1.0, 2.0], "counts": [0, 0]}
        assert psi_from_baseline_hist(h, np.array([0.5, 1.5])) == 0.0


class TestDiscreteColumnNoFalseDrift:
    """The histogram path must NOT flag discrete integer columns as drifted
    when current IS the baseline distribution — precisely what the old
    Gaussian-approx path got wrong (PSI ~17 on vintage_year)."""

    def test_vintage_year_no_spurious_drift(self):
        rng = np.random.default_rng(123)
        weights = np.array([5, 5, 8, 8, 10, 12, 15, 20, 25, 30, 20])
        weights = weights / weights.sum()
        years = rng.choice(np.arange(2014, 2025), size=1800, p=weights).astype(float)
        edges = np.linspace(years.min(), years.max(), 21)
        counts, _ = np.histogram(years, bins=edges)
        baseline_hist = {"edges": edges.tolist(), "counts": counts.tolist()}

        current = rng.choice(np.arange(2014, 2025), size=1800, p=weights).astype(float)
        p = psi_from_baseline_hist(baseline_hist, current)
        assert p < 0.3, (
            "same-weights resampling must not produce Gaussian-path-style "
            f"spurious PSI; got {p}"
        )


class TestCheckDriftHistogramPath:
    def test_histogram_baseline_reports_no_drift_on_identical_data(
        self, tmp_path: Path,
    ):
        """End-to-end: baseline with `_hist` + current == baseline -> no drift."""
        profile_dir = tmp_path / "public"
        profile_dir.mkdir()
        baseline_dir = profile_dir / "baselines"
        baseline_dir.mkdir()

        rng = np.random.default_rng(0)
        values = rng.normal(100, 15, 500)
        edges = np.linspace(values.min(), values.max(), 21)
        counts, _ = np.histogram(values, bins=edges)

        (baseline_dir / "funds.json").write_text(json.dumps({
            "x": {
                "count": 500, "mean": 100.0, "std": 15.0,
                "min": float(values.min()), "25%": 0, "50%": 0, "75%": 0,
                "max": float(values.max()),
                "_hist": {"edges": edges.tolist(), "counts": counts.tolist()},
            },
        }))
        pd.DataFrame({"x": values}).to_csv(profile_dir / "funds.csv", index=False)

        report = check_drift("public", threshold=0.2, data_root=tmp_path)
        assert report["drifted"] == {}
        assert report["checked"] >= 1


def test_model_card_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/model-card")
        assert resp.status_code == 200
        body = resp.json()
        assert "profile" in body
        assert "has_model" in body
        if body["has_model"]:
            assert "feature_columns" in body
            assert "metrics" in body
