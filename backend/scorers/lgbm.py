"""LightGBM scorer — loads artifacts produced by backend.train.train_lgbm.

Scorer output is the raw LambdaRank score mapped through a sigmoid so
consumers can treat it as a pseudo-probability in [0, 1] without the
calibration step being a hard requirement for Day-1 deployment.

Feature construction is delegated to `backend.scorers._lgbm_features`
so the training path and inference path produce byte-identical rows
(enforced by `tests/test_lgbm_inference_parity.py`).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.scorers.base import Scorer
from backend.scorers._lgbm_features import (
    align_matrix,
    build_features,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class LgbmScorer:
    """Lambdarank-trained LightGBM scorer over LP × fund features.

    Implements the `Scorer` protocol. Feature construction is delegated
    to the shared `_lgbm_features.build_features` helper so inference
    features are byte-identical to training features for the same
    (LP, fund) pair.
    """

    scorer_family: str = "lgbm"

    def __init__(
        self,
        profile: str,
        investors: pd.DataFrame,
        funds: pd.DataFrame,
        model_path: Path,
        meta_path: Path,
        artifacts_path: Path,
    ):
        self.profile = profile
        # Keep the raw frames around for `build_features` — merging needs
        # the plain `investor_id` / `fund_id` columns, not an index.
        self.investors = investors.reset_index(drop=True)
        self.funds = funds.reset_index(drop=True)
        self.booster = lgb.Booster(model_file=str(model_path))
        self.meta = json.loads(meta_path.read_text())
        with open(artifacts_path, "rb") as fh:
            artifacts = pickle.load(fh)
        self.encoders: dict[str, dict[str, int]] = artifacts["encoders"]
        self.feature_cols: list[str] = self.meta["feature_columns"]
        self.version: str = self.meta.get("version", "v0-lgbm")

    @classmethod
    def from_profile(
        cls, profile: str, investors: pd.DataFrame, funds: pd.DataFrame,
        models_root: Path = Path("backend/models"),
    ) -> "LgbmScorer":
        d = models_root / profile
        return cls(
            profile=profile,
            investors=investors,
            funds=funds,
            model_path=d / "lgbm.txt",
            meta_path=d / "lgbm_meta.json",
            artifacts_path=d / "lgbm_artifacts.pkl",
        )

    def _build_matrix(self, lp_id: int, fund_ids: list[int]) -> pd.DataFrame:
        """Build the feature matrix for (lp_id, fund_id_i) pairs using the
        shared `_lgbm_features.build_features` helper — the SAME code path
        `backend.train.train_lgbm` uses at training time.
        """
        pairs = pd.DataFrame({
            "investor_id": [lp_id] * len(fund_ids),
            "fund_id": list(fund_ids),
            "label": [0] * len(fund_ids),
        })
        df = build_features(pairs, self.investors, self.funds, self.encoders)
        return align_matrix(df, self.feature_cols)

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0)
        X = self._build_matrix(lp_id, fund_ids)
        raw = self.booster.predict(X)
        return _sigmoid(raw)

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]] | None:
        if not fund_ids:
            return []
        X = self._build_matrix(lp_id, fund_ids)
        # pred_contrib returns per-row SHAP-like contributions + a bias column
        contribs = self.booster.predict(X, pred_contrib=True)
        bias = contribs[:, -1]
        feat_contribs = contribs[:, :-1]
        cols = self.feature_cols

        # Single source of truth: configs/explain_groups.yaml (loaded once).
        from backend.explain import bucket_feature, load_explain_groups
        groups = load_explain_groups()
        _cache: dict[str, str] = {c: bucket_feature(c, groups) for c in cols}

        def _bucket(col: str) -> str:
            return _cache.get(col, "other")

        # Intentionally drop `bias` from the buckets. It's the LGBM booster's
        # expected output — constant across all funds for this LP — so it
        # explains nothing about why fund A was ranked above fund B. Showing
        # it as "other" was drowning the real signals.
        out: list[dict[str, float]] = []
        for i in range(len(fund_ids)):
            buckets: dict[str, float] = {
                "sector_match": 0.0, "vintage_match": 0.0, "size_fit": 0.0,
                "gp_quality": 0.0, "lp_history_similarity": 0.0,
                "geography_match": 0.0, "other": 0.0,
            }
            for j, col in enumerate(cols):
                buckets[_bucket(col)] += float(feat_contribs[i, j])
            out.append(buckets)
        return out
