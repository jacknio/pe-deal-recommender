"""Tests for backend.data_pipeline.regen_psi_baselines."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import numpy as np

from backend.data_pipeline.regen_psi_baselines import (
    _column_histogram,
    _describe_with_hist,
    main,
    regen,
)


def _setup_profile(tmp_path: Path) -> Path:
    profile_dir = tmp_path / "public"
    profile_dir.mkdir()
    pd.DataFrame({
        "investor_id": [0, 1, 2], "name": ["A", "B", "C"],
        "aum_usd_millions": [100.0, 200.0, 300.0],
    }).to_csv(profile_dir / "investors.csv", index=False)
    pd.DataFrame({
        "fund_id": [0, 1], "name": ["Fund A", "Fund B"],
        "target_size_usd_millions": [500.0, 1500.0],
    }).to_csv(profile_dir / "funds.csv", index=False)
    pd.DataFrame({
        "investor_id": [0, 1], "fund_id": [0, 1],
        "commitment_usd_millions": [50.0, 100.0],
    }).to_csv(profile_dir / "interactions.csv", index=False)
    return profile_dir


class TestRegen:
    def test_writes_three_baselines(self, tmp_path: Path):
        profile_dir = _setup_profile(tmp_path)
        summary = regen(profile_dir)
        assert set(summary.keys()) == {"investors", "funds", "interactions"}
        for name in ("investors", "funds", "interactions"):
            jp = profile_dir / "baselines" / f"{name}.json"
            assert jp.exists()

    def test_describe_stats_in_baseline(self, tmp_path: Path):
        profile_dir = _setup_profile(tmp_path)
        regen(profile_dir)
        funds_json = json.loads((profile_dir / "baselines/funds.json").read_text())
        assert "target_size_usd_millions" in funds_json
        stats = funds_json["target_size_usd_millions"]
        assert float(stats["count"]) == 2.0
        assert float(stats["mean"]) == 1000.0

    def test_row_counts_reported(self, tmp_path: Path):
        profile_dir = _setup_profile(tmp_path)
        summary = regen(profile_dir)
        assert summary["funds"]["row_count"] == 2
        assert summary["investors"]["row_count"] == 3

    def test_prior_row_count_tracked(self, tmp_path: Path):
        profile_dir = _setup_profile(tmp_path)
        # First run: no prior
        s1 = regen(profile_dir)
        assert s1["funds"]["prior_row_count"] is None

        # Mutate funds.csv to 1 row, rerun
        pd.DataFrame({
            "fund_id": [0], "name": ["Fund A"],
            "target_size_usd_millions": [500.0],
        }).to_csv(profile_dir / "funds.csv", index=False)
        s2 = regen(profile_dir)
        assert s2["funds"]["prior_row_count"] == 2.0
        assert s2["funds"]["row_count"] == 1

    def test_missing_csv_silently_skipped(self, tmp_path: Path):
        profile_dir = tmp_path / "public"
        profile_dir.mkdir()
        pd.DataFrame({"fund_id": [0], "x": [1.0]}).to_csv(
            profile_dir / "funds.csv", index=False,
        )
        summary = regen(profile_dir)
        assert set(summary.keys()) == {"funds"}

    def test_non_numeric_df_skipped(self, tmp_path: Path):
        """A table with no numeric columns emits no JSON."""
        profile_dir = tmp_path / "public"
        profile_dir.mkdir()
        pd.DataFrame({"id": ["a", "b"], "name": ["x", "y"]}).to_csv(
            profile_dir / "funds.csv", index=False,
        )
        summary = regen(profile_dir)
        assert "funds" not in summary
        assert not (profile_dir / "baselines/funds.json").exists() or \
               (profile_dir / "baselines/funds.json").read_text() == ""


class TestHistogram:
    def test_edges_and_counts_length(self):
        h = _column_histogram(np.arange(100, dtype=float), n_buckets=10)
        assert len(h["edges"]) == 11
        assert len(h["counts"]) == 10

    def test_counts_sum_to_input_size(self):
        values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        h = _column_histogram(values, n_buckets=5)
        assert sum(h["counts"]) == len(values)

    def test_constant_column_collapsed(self):
        h = _column_histogram(np.full(50, 7.0))
        assert len(h["edges"]) == 2
        assert h["counts"] == [50]

    def test_empty_input(self):
        h = _column_histogram(np.array([], dtype=float))
        assert h == {"edges": [], "counts": []}

    def test_infinities_dropped(self):
        values = np.array([1.0, 2.0, np.inf, -np.inf, np.nan, 3.0])
        h = _column_histogram(values, n_buckets=3)
        assert sum(h["counts"]) == 3


class TestDescribeWithHist:
    def test_each_col_gets_hist(self):
        df = pd.DataFrame({"a": range(50), "b": range(100, 150)})
        out = _describe_with_hist(df)
        assert "_hist" in out["a"]
        assert "_hist" in out["b"]
        # Original describe() keys preserved
        assert "mean" in out["a"]
        assert "std" in out["b"]


class TestDriftIntegration:
    """End-to-end: regen writes histograms, drift check reports ~0 PSI."""

    def test_baseline_matches_current_reports_no_drift(self, tmp_path: Path):
        """When the current data IS the baseline, PSI should be near zero."""
        from backend.monitoring.drift import check_drift

        profile_dir = tmp_path / "public"
        profile_dir.mkdir()
        # Enough rows to exceed the 30-row floor
        funds = pd.DataFrame({
            "fund_id": range(100),
            "vintage_year": np.random.default_rng(0).integers(2014, 2024, 100),
            "target_size_usd_millions": np.random.default_rng(1).uniform(100, 5000, 100),
        })
        funds.to_csv(profile_dir / "funds.csv", index=False)
        regen(profile_dir)

        report = check_drift(
            "public", threshold=0.2, data_root=tmp_path,
        )
        # No column should drift when current data == baseline
        assert report["drifted"] == {}
    def test_main_dry_run_does_not_write(self, tmp_path: Path, capsys):
        profile_dir = _setup_profile(tmp_path)
        rc = main([
            "--profile", "public", "--data-root", str(tmp_path), "--dry-run",
        ])
        assert rc == 0
        assert not (profile_dir / "baselines").exists()
        out = capsys.readouterr().out
        summary = json.loads(out)
        assert summary["funds"]["row_count"] == 2

    def test_main_writes_baselines(self, tmp_path: Path):
        profile_dir = _setup_profile(tmp_path)
        rc = main(["--profile", "public", "--data-root", str(tmp_path)])
        assert rc == 0
        assert (profile_dir / "baselines/funds.json").exists()

    def test_main_missing_profile_returns_1(self, tmp_path: Path):
        rc = main(["--profile", "public", "--data-root", str(tmp_path)])
        assert rc == 1
