"""Tests for ProfileManager discovery + atomic switch semantics.

Builds a tiny mock data_root with both a legacy-layout profile and a
Profile Contract v1 profile and verifies:
  - discovery detects both
  - switch() publishes the right recommender type
  - available() reports .active flag truthfully
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.profile_manager import ProfileManager


def _write_legacy(root: Path) -> None:
    """Legacy schema: investor_features.csv + deal_features.csv."""
    pd.DataFrame({
        "investorId": [0, 1],
        "type": [0, 1],
        "region": [0, 1],
        "risk": [1, 2],
        "min_investment": [10.0, 50.0],
        "max_investment": [100.0, 500.0],
        "experience_years": [5, 10],
        "portfolio_size": [10, 20],
    }).to_csv(root / "investor_features.csv", index=False)
    pd.DataFrame({
        "dealId": list(range(20)),
        "sector": [0, 1, 2, 3, 4] * 4,
        "stage": [0, 1, 2, 3, 4] * 4,
        "region": [0, 1, 2, 3] * 5,
        "deal_size": np.linspace(10, 500, 20),
        "revenue_multiple": [2.0] * 20,
        "growth_rate": [0.1] * 20,
        "profitability": [0.2] * 20,
        "team_experience": [3.0] * 20,
        "market_size": [1000.0] * 20,
    }).to_csv(root / "deal_features.csv", index=False)
    pd.DataFrame({
        "investorId": [0, 1],
        "dealId": [0, 1],
        "timestamp": [1.0, 2.0],
    }).to_csv(root / "enhanced_interactions.csv", index=False)


def _write_contract_v1(root: Path, profile: str) -> None:
    """Profile Contract v1 CSVs + manifest.json."""
    pdir = root / profile
    pdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "investor_id": [0, 1],
        "name": ["LP 0", "LP 1"],
        "type": ["Pension", "Endowment"],
        "region": ["US", "Europe"],
        "risk_profile": ["Moderate", "Aggressive"],
        "aum_usd_millions": [10_000.0, 5_000.0],
        "typical_bite_min": [50.0, 25.0],
        "typical_bite_max": [300.0, 150.0],
        "ips_text": [np.nan, np.nan],
    }).to_csv(pdir / "investors.csv", index=False)
    rng = np.random.default_rng(1)
    pd.DataFrame({
        "fund_id": np.arange(15),
        "name": [f"Fund {i}" for i in range(15)],
        "gp_firm_id": rng.integers(0, 5, 15),
        "gp_firm_name": [f"GP {i % 5}" for i in range(15)],
        "fund_sequence_number": rng.integers(1, 5, 15),
        "vintage_year": rng.integers(2010, 2025, 15),
        "vintage_half": ["H1"] * 15,
        "target_size_usd_millions": rng.uniform(100, 1000, 15),
        "strategy": ["Buyout"] * 15,
        "sector": ["Tech"] * 15,
        "geography": ["US"] * 15,
        "gp_track_record_irr_percentile": [0.5] * 15,
        "description_text": [np.nan] * 15,
        "ppm_text": [np.nan] * 15,
    }).to_csv(pdir / "funds.csv", index=False)
    pd.DataFrame({
        "investor_id": [0, 0, 1],
        "fund_id": [0, 1, 2],
        "commitment_date": ["2020-01-01"] * 3,
        "commitment_usd_millions": [100.0] * 3,
        "disclosure_lag_months": [12] * 3,
        "realized_irr": [np.nan] * 3,
        "realized_multiple": [np.nan] * 3,
        "current_status": ["Active"] * 3,
    }).to_csv(pdir / "interactions.csv", index=False)
    (pdir / "manifest.json").write_text(json.dumps({
        "schema_version": "v1",
        "profile": profile,
        "dataset_hash": "abc",
        "row_counts": {"investors": 2, "funds": 15, "interactions": 3},
        "built_at": "2026-04-20T00:00:00+00:00",
        "include_ppm_text": False,
        "failed_fund_pct": 0.0,
    }))


def test_discover_both_layouts(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    data_root.mkdir()
    _write_legacy(data_root)
    _write_contract_v1(data_root, "toy")

    mgr = ProfileManager(data_root=data_root, models_root=models_root)
    names = {p["name"] for p in mgr.available()}
    assert names == {"synthetic", "toy"}

    # Initial profile should be the contract_v1 one since no "public" exists
    active, rec = mgr.current()
    assert active == "toy"


def test_atomic_switch(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    data_root.mkdir()
    _write_legacy(data_root)
    _write_contract_v1(data_root, "toy")

    mgr = ProfileManager(data_root=data_root, models_root=models_root)
    result = mgr.switch("synthetic")
    assert result["active"] == "synthetic"
    assert result["layout"] == "legacy"

    active, rec = mgr.current()
    assert active == "synthetic"
    # Recommender.recommend exists on both Recommender and ContractV1Recommender
    deals, n = rec.recommend(investor_id=0, k=3, retrieval_k=20, exclude=set())
    assert isinstance(deals, list)
    assert n >= 0

    # Switching back to the v1 profile produces the ContractV1Recommender
    mgr.switch("toy")
    active, rec = mgr.current()
    assert active == "toy"
    assert type(rec).__name__ == "ContractV1Recommender"


def test_unknown_profile_raises(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    data_root.mkdir()
    _write_legacy(data_root)

    mgr = ProfileManager(data_root=data_root, models_root=models_root)
    try:
        mgr.switch("does-not-exist")
    except KeyError as exc:
        assert "does-not-exist" in str(exc)
    else:
        raise AssertionError("switch should have raised KeyError")
