"""Frozen-bge cosine-similarity baseline.

Uses the SAME frozen bge-large-en-v1.5 backbone as `TwoTowerTextScorer`
(singleton from `two_tower_text.get_text_encoder`) but applies NO learned
projection and NO calibration. Score = dot product of the normalised LP
description embedding and fund description embedding.

If this baseline is close to the trained TT-text ensemble's NDCG@10,
the learned projection + calibration is buying little — a strong
signal the ensemble is over-engineered for this data. If the ensemble
lifts materially, the learned projection is doing real work.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class CosineTextScorer:
    scorer_family: str = "cosine_text"
    version: str = "v1-bge-large-frozen"

    def __init__(
        self,
        investors: pd.DataFrame,
        funds: pd.DataFrame,
        profile: str,
    ):
        from backend.scorers.two_tower_text import (
            describe_fund, describe_lp, encode_texts,
        )
        self.profile = profile
        lp_texts = [describe_lp(row) for _, row in investors.iterrows()]
        fund_texts = [describe_fund(row) for _, row in funds.iterrows()]

        lp_ids = [int(x) for x in investors["investor_id"].tolist()]
        fund_ids = [int(x) for x in funds["fund_id"].tolist()]

        lp_embs = encode_texts(lp_texts) if lp_texts else np.zeros((0, 1024), dtype=np.float32)
        fund_embs = encode_texts(fund_texts) if fund_texts else np.zeros((0, 1024), dtype=np.float32)

        self._lp_embs: dict[int, np.ndarray] = {
            int(lp_id): lp_embs[i] for i, lp_id in enumerate(lp_ids)
        }
        self._fund_embs: dict[int, np.ndarray] = {
            int(fid): fund_embs[i] for i, fid in enumerate(fund_ids)
        }

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        lp_emb = self._lp_embs.get(int(lp_id))
        if lp_emb is None:
            return np.zeros(len(fund_ids), dtype=np.float32)
        fund_stack = np.stack([
            self._fund_embs.get(int(f), np.zeros_like(lp_emb))
            for f in fund_ids
        ])
        raw = fund_stack @ lp_emb  # bge embeddings are pre-normalised
        return ((raw + 1.0) / 2.0).astype(np.float32)

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]]:
        if not fund_ids:
            return []
        scores = self.score_pairs(lp_id, fund_ids)
        return [{"text_similarity": float(s), "other": 0.0} for s in scores]
