"""Tests for LightGBM training + scorer plumbing.

Trains on a tiny synthetic dataset inside a tmp directory so the test is
fast and doesn't depend on the shipped public profile.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.scorers.base import Scorer
from backend.scorers.lgbm import LgbmScorer
from backend.train.train_lgbm import train_profile


def _write_synthetic_profile(root: Path) -> Path:
    """Write minimal Profile Contract v1 CSVs with enough rows to train."""
    profile_dir = root / "toy"
    profile_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    n_funds = 60
    funds = pd.DataFrame({
        "fund_id": np.arange(n_funds),
        "name": [f"Fund {i}" for i in range(n_funds)],
        "gp_firm_id": rng.integers(0, 10, n_funds),
        "gp_firm_name": [f"GP {i % 10}" for i in range(n_funds)],
        "fund_sequence_number": rng.integers(1, 6, n_funds),
        "vintage_year": rng.integers(2010, 2025, n_funds),
        "vintage_half": rng.choice(["H1", "H2"], n_funds),
        "target_size_usd_millions": rng.uniform(100, 3000, n_funds),
        "strategy": rng.choice(["Buyout", "Growth", "VC"], n_funds),
        "sector": rng.choice(["Tech", "Health", "Energy"], n_funds),
        "geography": rng.choice(["US", "Europe"], n_funds),
        "gp_track_record_irr_percentile": rng.uniform(0.1, 0.9, n_funds),
        "description_text": np.nan,
        "ppm_text": np.nan,
    })

    investors = pd.DataFrame({
        "investor_id": [0, 1, 2],
        "name": ["LP A", "LP B", "LP C"],
        "type": ["Pension", "Endowment", "Pension"],
        "region": ["US", "Europe", "US"],
        "risk_profile": ["Moderate", "Aggressive", "Conservative"],
        "aum_usd_millions": [10_000.0, 5_000.0, 20_000.0],
        "typical_bite_min": [50.0, 25.0, 100.0],
        "typical_bite_max": [300.0, 150.0, 500.0],
        "ips_text": [np.nan] * 3,
    })

    # 30 interactions, roughly balanced across LPs + vintages
    inter_rows = []
    for lp_id in investors["investor_id"]:
        fund_sample = rng.choice(n_funds, size=10, replace=False)
        for fid in fund_sample:
            vy = int(funds.loc[fid, "vintage_year"])
            inter_rows.append({
                "investor_id": int(lp_id),
                "fund_id": int(fid),
                "commitment_date": f"{vy}-01-01",
                "commitment_usd_millions": float(rng.uniform(50, 200)),
                "disclosure_lag_months": 12,
                "realized_irr": np.nan,
                "realized_multiple": np.nan,
                "current_status": "Active",
            })
    interactions = pd.DataFrame(inter_rows)

    funds.to_csv(profile_dir / "funds.csv", index=False)
    investors.to_csv(profile_dir / "investors.csv", index=False)
    interactions.to_csv(profile_dir / "interactions.csv", index=False)
    return profile_dir


def test_lgbm_train_and_score(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_synthetic_profile(data_root)

    metrics = train_profile("toy", data_root, models_root)
    assert metrics.n_train > 0
    assert (models_root / "toy" / "lgbm.txt").exists()
    assert (models_root / "toy" / "lgbm_meta.json").exists()
    assert (models_root / "toy" / "lgbm_artifacts.pkl").exists()

    investors = pd.read_csv(data_root / "toy" / "investors.csv")
    funds = pd.read_csv(data_root / "toy" / "funds.csv")
    scorer = LgbmScorer.from_profile("toy", investors, funds, models_root=models_root)

    assert isinstance(scorer, Scorer)
    assert scorer.scorer_family == "lgbm"
    assert scorer.profile == "toy"

    fund_ids = funds["fund_id"].iloc[:10].tolist()
    scores = scorer.score_pairs(0, fund_ids)
    assert scores.shape == (10,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Empty fund list is handled
    assert scorer.score_pairs(0, []).shape == (0,)

    # Unknown LP doesn't crash
    scores_unknown = scorer.score_pairs(9999, fund_ids)
    assert scores_unknown.shape == (10,)


def test_lgbm_explain_buckets(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_synthetic_profile(data_root)
    train_profile("toy", data_root, models_root)

    investors = pd.read_csv(data_root / "toy" / "investors.csv")
    funds = pd.read_csv(data_root / "toy" / "funds.csv")
    scorer = LgbmScorer.from_profile("toy", investors, funds, models_root=models_root)

    fund_ids = funds["fund_id"].iloc[:5].tolist()
    expl = scorer.explain_pairs(0, fund_ids)
    assert expl is not None
    assert len(expl) == 5
    expected_buckets = {
        "sector_match", "vintage_match", "size_fit", "gp_quality",
        "lp_history_similarity", "geography_match", "other",
    }
    for row in expl:
        assert set(row.keys()) == expected_buckets
        for v in row.values():
            assert isinstance(v, float)
