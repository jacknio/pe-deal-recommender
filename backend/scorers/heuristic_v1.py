"""Heuristic scorer for Profile Contract v1 CSVs.

Used when a profile has no trained LightGBM model yet (e.g. a freshly-
dropped `private` profile snapshot). Exposes the same Scorer protocol as
`LgbmScorer` so the recommender is indifferent to which backend is active.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_norm(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy()
    lo, hi = float(np.nanmin(numeric) if numeric.size else 0.0), float(np.nanmax(numeric) if numeric.size else 0.0)
    if hi <= lo:
        return np.zeros_like(numeric)
    return (numeric - lo) / (hi - lo)


class HeuristicV1Scorer:
    scorer_family: str = "heuristic"
    version: str = "v1.1-contract-v1"

    def __init__(
        self,
        investors: pd.DataFrame,
        funds: pd.DataFrame,
        profile: str,
        interactions: pd.DataFrame | None = None,
    ):
        self.investors = investors.set_index("investor_id", drop=False)
        self.funds = funds.set_index("fund_id", drop=False)
        self.profile = profile
        # (investor_id, gp_firm_name) → count of prior commitments. Empty when
        # interactions not supplied (used by training/ablation paths that
        # can't use commitment history as a feature).
        self._lp_gp_counts: dict[tuple[int, str], int] = {}
        if interactions is not None and not interactions.empty:
            slim = funds[["fund_id", "gp_firm_name"]]
            enriched = interactions.merge(slim, on="fund_id", how="left")
            enriched["gp_firm_name"] = enriched["gp_firm_name"].fillna("").astype(str).str.strip()
            counts = enriched.groupby(["investor_id", "gp_firm_name"]).size()
            self._lp_gp_counts = {
                (int(lp), str(gp)): int(n) for (lp, gp), n in counts.items() if gp
            }

    _BASE_MAX: float = 2.0 + 2.8 + 1.5 + 0.5     # 6.8 — base four-signal max
    _GP_REL_BOOST_MAX: float = 0.30              # additive, after base normalization

    def _components(self, lp_id: int, fund_ids: list[int]) -> dict[str, np.ndarray]:
        n = len(fund_ids)
        keys = ("geo", "size_fit", "gp_quality", "sequence", "gp_relationship")
        if lp_id not in self.investors.index:
            return {k: np.zeros(n) for k in keys}
        lp = self.investors.loc[lp_id]
        if isinstance(lp, pd.DataFrame):
            lp = lp.iloc[0]
        rows = self.funds.reindex(fund_ids)

        geo = (rows["geography"].astype(str).to_numpy() == str(lp.get("region") or "")).astype(float) * 2.0

        size = pd.to_numeric(rows["target_size_usd_millions"], errors="coerce").fillna(0.0).to_numpy()
        bmin = float(lp.get("typical_bite_min") or 0.0)
        bmax_raw = lp.get("typical_bite_max")
        bmax = float(bmax_raw) if pd.notna(bmax_raw) else float("inf")
        size_fit = ((size >= bmin) & (size <= bmax)).astype(float) * 2.8

        gp_quality = _safe_norm(rows["gp_track_record_irr_percentile"]) * 1.5
        sequence = _safe_norm(rows["fund_sequence_number"]) * 0.5

        # GP relationship: ADDITIVE boost after base normalization. Zero when
        # LP has no commitments to the fund's GP firm → base four-signal
        # ranking is unchanged (including cold-start where this is always 0).
        # Saturating: log1p(count)/log(11) → 0 at zero history, ~1 at 10+
        # prior commitments. Scaled by _GP_REL_BOOST_MAX.
        gp_relationship = np.zeros(n)
        if self._lp_gp_counts:
            gp_names = rows["gp_firm_name"].fillna("").astype(str).str.strip().to_numpy()
            denom = float(np.log(11.0))
            for i, gp in enumerate(gp_names):
                count = self._lp_gp_counts.get((int(lp_id), gp), 0)
                if count > 0:
                    gp_relationship[i] = min(
                        1.0, float(np.log1p(count)) / denom
                    ) * self._GP_REL_BOOST_MAX

        return {
            "geo": geo, "size_fit": size_fit, "gp_quality": gp_quality,
            "sequence": sequence, "gp_relationship": gp_relationship,
        }

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0)
        c = self._components(lp_id, fund_ids)
        base = (c["geo"] + c["size_fit"] + c["gp_quality"] + c["sequence"]) / self._BASE_MAX
        return np.clip(base + c["gp_relationship"], 0.0, 1.0)

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]]:
        if not fund_ids:
            return []
        c = self._components(lp_id, fund_ids)
        bm = self._BASE_MAX
        out: list[dict[str, float]] = []
        for i in range(len(fund_ids)):
            out.append({
                "sector_match": 0.0,
                "vintage_match": 0.0,
                "size_fit": float(c["size_fit"][i] / bm),
                "gp_quality": float(c["gp_quality"][i] / bm),
                "lp_history_similarity": float(c["gp_relationship"][i]),
                "geography_match": float(c["geo"][i] / bm),
                "other": float(c["sequence"][i] / bm),
            })
        return out
