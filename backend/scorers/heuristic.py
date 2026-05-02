"""HeuristicScorer wraps the hand-tuned heuristic from backend/inference.py
in the Scorer interface, for use as a baseline + Day-1 fallback profile."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


_SECTOR_MAP: dict[int, str] = {
    0: "Technology", 1: "Healthcare", 2: "Finance", 3: "Energy", 4: "Consumer",
}
_STAGE_MAP: dict[int, str] = {
    0: "Seed", 1: "Series A", 2: "Series B", 3: "Growth", 4: "Late",
}
_REGION_MAP: dict[int, str] = {
    0: "North America", 1: "Europe", 2: "Asia", 3: "Other",
}
_RISK_MAP: dict[int, str] = {
    0: "Conservative", 1: "Moderate", 2: "Aggressive",
}
_STAGE_RANK = {"seed": 0, "series a": 1, "series b": 2, "growth": 3, "late": 4}


def _decode(value: Any, mapping: dict[int, str]) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        text = value.strip()
        return mapping.get(int(text), text) if text.isdigit() else text
    if isinstance(value, (int, np.integer)):
        return mapping.get(int(value), str(int(value)))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        v = int(value)
        return mapping.get(v, str(v))
    return str(value)


def _stage_rank(stage: Any) -> int:
    if isinstance(stage, (int, np.integer)):
        return int(stage)
    if isinstance(stage, (float, np.floating)) and float(stage).is_integer():
        return int(stage)
    return _STAGE_RANK.get(str(stage).strip().lower(), 2)


def _norm_series(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    v_min, v_max = numeric.min(), numeric.max()
    if pd.isna(v_min) or pd.isna(v_max) or v_max <= v_min:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (numeric - v_min) / (v_max - v_min)


class HeuristicScorer:
    profile: str
    version: str = "v1.0"
    scorer_family: str = "heuristic"

    def __init__(self, investors: pd.DataFrame, funds: pd.DataFrame, profile: str = "synthetic"):
        self.investors = investors
        self.funds = funds
        self.profile = profile

    def _compute_components(self, lp_id: int, fund_ids: list[int]) -> dict[str, np.ndarray]:
        inv_rows = self.investors[self.investors["investorId"] == lp_id]
        if inv_rows.empty:
            n = len(fund_ids)
            return {k: np.zeros(n) for k in
                    ("geo", "size_fit", "stage_fit", "growth", "profit", "team")}
        investor = inv_rows.iloc[0]

        candidates = self.funds[self.funds["dealId"].isin(fund_ids)].set_index("dealId").reindex(fund_ids)
        n = len(candidates)
        zero = np.zeros(n)

        geo = zero.copy()
        inv_region = investor.get("region")
        if "region" in candidates.columns and inv_region is not None and not pd.isna(inv_region):
            geo = (candidates["region"].values == inv_region).astype(float) * 2.0

        size_fit = zero.copy()
        if "deal_size" in candidates.columns:
            min_inv = float(investor.get("min_investment", 0.0) or 0.0)
            max_val = investor.get("max_investment")
            max_inv = float(max_val) if max_val is not None and not pd.isna(max_val) else float("inf")
            in_range = ((candidates["deal_size"] >= min_inv) & (candidates["deal_size"] <= max_inv)).values
            size_fit = in_range.astype(float) * 2.8

        stage_fit = zero.copy()
        if "stage" in candidates.columns:
            stage_rank = candidates["stage"].map(_stage_rank).values
            risk_label = _decode(investor.get("risk"), _RISK_MAP).lower()
            if risk_label == "conservative":
                stage_fit = (stage_rank >= 3).astype(float) * 1.6
            elif risk_label == "aggressive":
                stage_fit = (stage_rank <= 1).astype(float) * 1.6
            else:
                stage_fit = np.clip(1.0 - np.abs(stage_rank - 2.0) / 3.0, 0, None) * 1.2

        growth = (_norm_series(candidates["growth_rate"]).values * 1.0
                  if "growth_rate" in candidates.columns else zero.copy())
        profit = (_norm_series(candidates["profitability"]).values * 0.8
                  if "profitability" in candidates.columns else zero.copy())
        team = (_norm_series(candidates["team_experience"]).values * 0.5
                if "team_experience" in candidates.columns else zero.copy())

        return {"geo": geo, "size_fit": size_fit, "stage_fit": stage_fit,
                "growth": growth, "profit": profit, "team": team}

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        c = self._compute_components(lp_id, fund_ids)
        raw = c["geo"] + c["size_fit"] + c["stage_fit"] + c["growth"] + c["profit"] + c["team"]
        max_possible = 2.0 + 2.8 + 1.6 + 1.0 + 0.8 + 0.5  # = 8.7
        return np.clip(raw / max_possible, 0.0, 1.0)

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]]:
        c = self._compute_components(lp_id, fund_ids)
        max_possible = 8.7
        out: list[dict[str, float]] = []
        for i in range(len(fund_ids)):
            other = (c["stage_fit"][i] + c["growth"][i] + c["profit"][i] + c["team"][i]) / max_possible
            out.append({
                "sector_match": 0.0,
                "vintage_match": 0.0,
                "size_fit": float(c["size_fit"][i] / max_possible),
                "gp_quality": 0.0,
                "lp_history_similarity": 0.0,
                "geography_match": float(c["geo"][i] / max_possible),
                "other": float(other),
            })
        return out
