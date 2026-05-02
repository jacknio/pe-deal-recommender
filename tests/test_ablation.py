"""Phase 10 ablation runner tests.

Builds a tiny profile on disk, trains a LightGBM model, runs the ablation,
and verifies the report shape + deterministic random baseline.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.ablation import run_ablation, _RandomScorer
from backend.train.train_lgbm import train_profile


def _write_toy_profile(root: Path) -> Path:
    pdir = root / "toy"
    pdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    n = 80
    funds = pd.DataFrame({
        "fund_id": np.arange(n),
        "name": [f"Fund {i}" for i in range(n)],
        "gp_firm_id": rng.integers(0, 8, n),
        "gp_firm_name": [f"GP {i % 8}" for i in range(n)],
        "fund_sequence_number": rng.integers(1, 5, n),
        "vintage_year": rng.integers(2015, 2026, n),
        "vintage_half": rng.choice(["H1", "H2"], n),
        "target_size_usd_millions": rng.uniform(100, 2000, n),
        "strategy": rng.choice(["Buyout", "Growth"], n),
        "sector": rng.choice(["Tech", "Health"], n),
        "geography": rng.choice(["US", "Europe"], n),
        "gp_track_record_irr_percentile": rng.uniform(0.1, 0.9, n),
        "description_text": [np.nan] * n,
        "ppm_text": [np.nan] * n,
    })
    investors = pd.DataFrame({
        "investor_id": [0, 1, 2],
        "name": ["A", "B", "C"],
        "type": ["Pension", "Endowment", "Pension"],
        "region": ["US", "Europe", "US"],
        "risk_profile": ["Moderate", "Aggressive", "Conservative"],
        "aum_usd_millions": [10_000, 5_000, 20_000],
        "typical_bite_min": [50.0, 25.0, 100.0],
        "typical_bite_max": [300.0, 150.0, 500.0],
        "ips_text": [np.nan] * 3,
    })
    rows = []
    # Ensure each LP has at least some holdout positives (vintage>=2023)
    holdout_candidates = funds[funds["vintage_year"] >= 2023]["fund_id"].to_numpy()
    for lp_id in investors["investor_id"]:
        train_sample = rng.choice(funds[funds["vintage_year"] < 2023]["fund_id"].to_numpy(), size=5, replace=False)
        hold_sample = rng.choice(holdout_candidates, size=3, replace=False)
        for fid in np.concatenate([train_sample, hold_sample]):
            vy = int(funds.loc[fid, "vintage_year"])
            rows.append({
                "investor_id": int(lp_id), "fund_id": int(fid),
                "commitment_date": f"{vy}-01-01",
                "commitment_usd_millions": 100.0,
                "disclosure_lag_months": 12,
                "realized_irr": np.nan, "realized_multiple": np.nan,
                "current_status": "Active",
            })
    interactions = pd.DataFrame(rows)

    funds.to_csv(pdir / "funds.csv", index=False)
    investors.to_csv(pdir / "investors.csv", index=False)
    interactions.to_csv(pdir / "interactions.csv", index=False)
    return pdir


def test_random_scorer_deterministic():
    s1 = _RandomScorer(seed=1)
    s2 = _RandomScorer(seed=1)
    np.testing.assert_allclose(s1.score_pairs(0, [0, 1, 2, 3, 4]),
                               s2.score_pairs(0, [0, 1, 2, 3, 4]))


def test_run_ablation_without_lgbm(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_toy_profile(data_root)

    # No trained model yet → report should have random + heuristic only
    report = run_ablation("toy", data_root=data_root, models_root=models_root)
    names = {e["name"] for e in report["experiments"]}
    assert "random_baseline" in names
    assert "heuristic_v1" in names
    assert "lgbm_lambdarank" not in names

    ablation_path = models_root / "toy" / "ablation.json"
    assert ablation_path.exists()
    assert json.loads(ablation_path.read_text())["profile"] == "toy"


def test_run_ablation_with_lgbm(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_toy_profile(data_root)

    # Train then ablate — LGBM row should appear
    train_profile("toy", data_root, models_root)
    report = run_ablation("toy", data_root=data_root, models_root=models_root)
    names = {e["name"] for e in report["experiments"]}
    assert "lgbm_lambdarank" in names

    # Every experiment's delta_* fields exist and are floats
    for exp in report["experiments"]:
        for k in ("delta_hit_at_10_vs_random", "delta_ndcg_at_10_vs_random", "delta_mrr_vs_random"):
            assert isinstance(exp[k], float)


def test_run_ablation_includes_cold_start(tmp_path: Path):
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_toy_profile(data_root)
    train_profile("toy", data_root, models_root)
    report = run_ablation("toy", data_root=data_root, models_root=models_root)
    assert "cold_start" in report
    cs = report["cold_start"]
    assert cs["status"] in ("evaluated", "insufficient_data")
    if cs["status"] == "evaluated":
        assert isinstance(cs["experiments"], list)
        assert "n_cold_funds" in cs
        assert isinstance(cs["n_cold_funds_per_lp"], dict)
