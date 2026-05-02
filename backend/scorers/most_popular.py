"""Most-popular-fund baseline.

LP-agnostic scorer: ranks funds by training-split commitment count,
`log1p`-transformed and normalised to [0, 1] across the pool. A learned
scorer that doesn't beat this on NDCG@10 is not doing any personalisation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class MostPopularScorer:
    scorer_family: str = "popularity"
    version: str = "v1"

    def __init__(
        self,
        investors: pd.DataFrame,
        funds: pd.DataFrame,
        profile: str,
        interactions: pd.DataFrame,
    ):
        self.profile = profile
        self.investors = investors
        self.funds = funds
        commits_per_fund = (
            interactions.groupby("fund_id").size() if not interactions.empty
            else pd.Series(dtype=int)
        )
        log_scores = np.log1p(commits_per_fund.values.astype(np.float64))
        lo = float(log_scores.min()) if log_scores.size else 0.0
        hi = float(log_scores.max()) if log_scores.size else 0.0
        span = hi - lo if hi > lo else 1.0
        normed = (log_scores - lo) / span if log_scores.size else log_scores
        self._scores: dict[int, float] = dict(
            zip(
                (int(fid) for fid in commits_per_fund.index),
                normed.tolist(),
            )
        )

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        return np.array(
            [self._scores.get(int(f), 0.0) for f in fund_ids], dtype=np.float32
        )

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]]:
        if not fund_ids:
            return []
        scores = self.score_pairs(lp_id, fund_ids)
        return [{"popularity": float(s), "other": 0.0} for s in scores]
