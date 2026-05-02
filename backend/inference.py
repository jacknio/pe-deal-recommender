"""In-process inference wrapper for the FastAPI lifespan.

Ships a stub that returns deterministic made-up scores so the web layer can
be exercised end-to-end before trained checkpoints are available.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.scorers.heuristic import HeuristicScorer
from backend.scorers.base import Scorer


_INVESTOR_CSV_CANDIDATES = ("investors.csv", "investor_features.csv")
_DEAL_CSV_CANDIDATES = ("deals.csv", "deal_features.csv")

# Decoders for the upstream synthetic CSVs (integer-coded categoricals).
# When the real CSVs ship with string categoricals, _decode passes them
# through unchanged, so this can stay in place.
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
    """Decode an int/float-coded categorical to its label; pass strings through."""
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return mapping.get(int(text), text)
        return text
    if isinstance(value, (int, np.integer)):
        return mapping.get(int(value), str(int(value)))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        v = int(value)
        return mapping.get(v, str(v))
    return str(value)


def _stage_rank(stage: Any) -> int:
    """Map a stage (int, float, or string) to its ordinal rank 0..4."""
    if isinstance(stage, (int, np.integer)):
        return int(stage)
    if isinstance(stage, (float, np.floating)) and float(stage).is_integer():
        return int(stage)
    return _STAGE_RANK.get(str(stage).strip().lower(), 2)


def _norm_series(values: pd.Series) -> pd.Series:
    """Min-max normalize a numeric series to [0, 1]; zeros if flat."""
    numeric = pd.to_numeric(values, errors="coerce")
    v_min, v_max = numeric.min(), numeric.max()
    if pd.isna(v_min) or pd.isna(v_max) or v_max <= v_min:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (numeric - v_min) / (v_max - v_min)


def _read_first_existing(data_dir: Path, candidates: tuple[str, ...]) -> pd.DataFrame:
    for name in candidates:
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(
        f"None of {candidates} found in {data_dir}. "
        "Run data_generation.ipynb to produce the CSVs."
    )


@dataclass
class Recommender:
    investors: pd.DataFrame
    deals: pd.DataFrame
    scorer: Scorer
    model_versions: dict[str, str]

    @classmethod
    def load(cls, data_dir: Path) -> "Recommender":
        investors = _read_first_existing(data_dir, _INVESTOR_CSV_CANDIDATES)
        deals = _read_first_existing(data_dir, _DEAL_CSV_CANDIDATES)
        scorer = HeuristicScorer(investors=investors, funds=deals, profile="synthetic")
        return cls(
            investors=investors,
            deals=deals,
            scorer=scorer,
            model_versions={"two_tower": f"heuristic-{scorer.version}",
                            "deep_ranker": f"heuristic-{scorer.version}"},
        )

    def recommend(
        self, investor_id: int, k: int, retrieval_k: int, exclude: set[int]
    ) -> tuple[list[dict[str, Any]], int]:
        inv_rows = self.investors[self.investors["investorId"] == investor_id]
        if inv_rows.empty:
            return [], 0

        candidates = self.deals[~self.deals["dealId"].isin(exclude)]
        if candidates.empty:
            return [], 0

        candidate_ids = candidates["dealId"].astype(int).tolist()
        scores = self.scorer.score_pairs(investor_id, candidate_ids)
        explanations = self.scorer.explain_pairs(investor_id, candidate_ids) or [
            {"sector_match": 0.0, "vintage_match": 0.0, "size_fit": 0.0, "gp_quality": 0.0,
             "lp_history_similarity": 0.0, "geography_match": 0.0, "other": float(s)}
            for s in scores
        ]

        # Stage 1 (retrieval): top max(k, retrieval_k) by score.
        order = np.argsort(-scores)
        retrieval_n = max(k, retrieval_k)
        ranked_idx = order[:retrieval_n]
        retrieved = len(ranked_idx)
        top_idx = ranked_idx[:k]

        deals_out: list[dict[str, Any]] = []
        for idx in top_idx:
            row = candidates.iloc[int(idx)]
            deals_out.append({
                "deal_id": int(row["dealId"]),
                "name": str(row.get("name", f"Deal #{int(row['dealId'])}")),
                "gp_name": str(row.get("gp_name", "")),
                "sector": _decode(row.get("sector"), _SECTOR_MAP),
                "stage":  _decode(row.get("stage"),  _STAGE_MAP),
                "region": _decode(row.get("region"), _REGION_MAP),
                "deal_size":        round(float(row.get("deal_size", 0.0)), 1),
                "revenue_multiple": round(float(row.get("revenue_multiple", 0.0)), 2),
                "growth_rate":      round(float(row.get("growth_rate", 0.0)), 3),
                "market_size":      round(float(row.get("market_size", 0.0)), 1),
                "team_experience":  round(float(row.get("team_experience", 0.0)), 2),
                "score":            round(float(scores[idx]), 3),
                "feature_contributions": {
                    k_: round(float(v), 3) for k_, v in explanations[int(idx)].items()
                },
            })
        return deals_out, retrieved

    def investor_name(self, investor_id: int) -> str:
        row = self.investors[self.investors["investorId"] == investor_id]
        if row.empty:
            return ""
        return str(row.iloc[0].get("name", f"Investor #{investor_id}"))
