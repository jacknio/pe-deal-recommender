"""Parity test: LgbmScorer.score_pairs features byte-match the training
path for the same (LP, fund) pairs.

Catches future drift between training and serving. The root cause of the
D14 ablation-NDCG=0 regression was exactly this kind of drift — encoder
scope at training time was narrower than at inference, and the negative
pool at training time was narrower than the ablation pool. This test
pins the feature matrix so that class of bug fails loudly at CI time
rather than silently at inference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backend.scorers._lgbm_features import (
    align_matrix,
    build_features,
    fit_encoders_from_raw,
)
from backend.scorers.lgbm import LgbmScorer
from backend.train.train_lgbm import train_profile

from tests.test_lgbm_scorer import _write_synthetic_profile


def test_train_inference_feature_parity(tmp_path: Path):
    """Features built via `_lgbm_features.build_features` (training path)
    must be byte-identical to `LgbmScorer._build_matrix` output (inference
    path) for the same (LP, fund) pairs."""
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_synthetic_profile(data_root)

    train_profile("toy", data_root, models_root)

    investors = pd.read_csv(data_root / "toy" / "investors.csv")
    funds = pd.read_csv(data_root / "toy" / "funds.csv")
    scorer = LgbmScorer.from_profile("toy", investors, funds, models_root=models_root)

    lp = 0
    fund_ids = funds["fund_id"].iloc[:10].tolist()

    # Training-path features: re-fit encoders exactly the way train_profile
    # does (raw CSVs) so we're comparing apples to apples. If encoders
    # diverge from what the scorer loaded from the pickle, that's the
    # exact D14 bug — fail.
    train_encoders = fit_encoders_from_raw(investors, funds)
    assert train_encoders == scorer.encoders, (
        "Encoders fit from raw CSVs at test time differ from encoders "
        "persisted by train_profile — the training pipeline is not using "
        "the shared _lgbm_features.fit_encoders_from_raw helper."
    )

    pairs = pd.DataFrame({
        "investor_id": [lp] * len(fund_ids),
        "fund_id": fund_ids,
        "label": [0] * len(fund_ids),
    })
    train_feats = align_matrix(
        build_features(pairs, investors, funds, scorer.encoders),
        scorer.feature_cols,
    ).reset_index(drop=True)
    inference_feats = scorer._build_matrix(lp, fund_ids).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        train_feats.astype("float64"),
        inference_feats.astype("float64"),
        check_exact=False, atol=1e-9, rtol=0,
    )


def test_lgbm_score_spread_on_widened_pool(tmp_path: Path):
    """Non-regression: scoring across all toy funds produces non-degenerate
    score variance (std > 1e-4). A std < 1e-4 means the booster collapsed,
    which is the runtime fingerprint of the D14 regression.
    """
    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    _write_synthetic_profile(data_root)
    train_profile("toy", data_root, models_root)
    investors = pd.read_csv(data_root / "toy" / "investors.csv")
    funds = pd.read_csv(data_root / "toy" / "funds.csv")
    scorer = LgbmScorer.from_profile("toy", investors, funds, models_root=models_root)
    scores = scorer.score_pairs(0, funds["fund_id"].tolist())
    assert scores.shape == (len(funds),)
    assert float(scores.std()) > 1e-4, f"scores collapsed: std={scores.std()}"


def test_geo_match_is_derived_from_raw_strings(tmp_path: Path):
    """`geo_match` must be computed from raw investor/fund strings BEFORE
    ordinal encoding. Comparing post-encoded integers would always-false
    because `region` and `geography` use separate encoders with different
    code spaces — the legacy bug that made `geo_match` dead weight.
    """
    data_root = tmp_path / "data"
    _write_synthetic_profile(data_root)
    investors = pd.read_csv(data_root / "toy" / "investors.csv")
    funds = pd.read_csv(data_root / "toy" / "funds.csv")
    encoders = fit_encoders_from_raw(investors, funds)

    # LP 0 is "US"; pick a US fund and a Europe fund from the toy set.
    us_fund = int(funds[funds["geography"] == "US"]["fund_id"].iloc[0])
    eu_fund = int(funds[funds["geography"] == "Europe"]["fund_id"].iloc[0])
    pairs = pd.DataFrame({
        "investor_id": [0, 0],
        "fund_id": [us_fund, eu_fund],
        "label": [0, 0],
    })
    df = build_features(pairs, investors, funds, encoders)
    assert int(df.iloc[0]["geo_match"]) == 1, "US LP × US fund should geo_match=1"
    assert int(df.iloc[1]["geo_match"]) == 0, "US LP × EU fund should geo_match=0"
