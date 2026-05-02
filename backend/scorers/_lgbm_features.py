"""Single source of truth for the LightGBM ranker's feature matrix.

Both `backend.train.train_lgbm` and `backend.scorers.lgbm.LgbmScorer`
must produce byte-identical feature rows for the same (LP, fund) pair —
otherwise the booster sees one distribution at training time and a
different one at inference. That's precisely the D14-era bug that
flushed ablation NDCG to 0.

Keep this module pure (no I/O, no model loading). Inputs are raw
DataFrames + an encoder dict; outputs are the aligned feature matrix.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# ─────────────────────── Column groups (public contract) ──────────────

_LP_CAT: list[str] = ["type", "region", "risk_profile"]
# Dropped `vintage_half` — constant "H1" across the public profile (audit
# found it contributes zero signal but was eating LGBM split budget).
_FUND_CAT: list[str] = ["gp_firm_name", "strategy", "sector", "geography"]
# Columns that distinguish scraped-observed values from build_dataset.py
# fallback sentinels (Buyout/Diversified/US). Used to rewrite the fund
# categoricals so defaulted rows don't collide with genuine Buyouts.
_FUND_SOURCE_COLS: dict[str, str] = {
    "strategy": "strategy_source",
    "sector": "sector_source",
    "geography": "geography_source",
}
_LP_NUM: list[str] = ["aum_usd_millions", "typical_bite_min", "typical_bite_max"]
# Dropped `gp_track_record_irr_percentile` — constant 0.5 sentinel across
# all 1,962 funds (never populated by scrapers).
_FUND_NUM: list[str] = [
    "fund_sequence_number", "vintage_year", "target_size_usd_millions",
]


def lp_cat_cols() -> list[str]:
    return list(_LP_CAT)


def fund_cat_cols() -> list[str]:
    return list(_FUND_CAT)


def lp_num_cols() -> list[str]:
    return list(_LP_NUM)


def fund_num_cols() -> list[str]:
    return list(_FUND_NUM)


def fund_source_cols() -> dict[str, str]:
    return dict(_FUND_SOURCE_COLS)


def feature_cols() -> list[str]:
    """Canonical feature column order — training AND inference use this."""
    return _LP_CAT + _LP_NUM + _FUND_CAT + _FUND_NUM + ["size_fit", "geo_match"]


# ─────────────────────── Encoder helpers (deterministic) ──────────────

def fit_ordinal(series: pd.Series) -> dict[str, int]:
    """Build a deterministic string→int map for a categorical series.
    Unknown values at inference map to -1 (LightGBM treats as missing)."""
    unique_vals = sorted({str(v) for v in series.dropna().unique()})
    return {v: i for i, v in enumerate(unique_vals)}


def apply_ordinal(series: pd.Series, mapping: dict[str, int]) -> pd.Series:
    return series.astype(str).map(mapping).fillna(-1).astype("int32")


def fit_encoders_from_raw(
    investors: pd.DataFrame, funds: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    """Fit one ordinal encoder per categorical column, scoped to the
    RAW investors / funds CSVs (not a train-time join).

    Rationale: ordinal codes are stable integer IDs, not features the way
    text embeddings are. Fitting on the training join (as the legacy
    pipeline did) meant any novel 2023+ GP / strategy / sector that first
    appeared in the val split mapped to -1, crowding that bucket and
    killing discrimination. Fit on the full profile once and every fund
    lands at the exact numerical position the tree learned splits for.

    We apply `_rewrite_defaults` to the fund frame first so the
    `__default__` sentinel is in the encoder vocabulary.
    """
    encoders: dict[str, dict[str, int]] = {}
    for col in _LP_CAT:
        if col in investors.columns:
            encoders[col] = fit_ordinal(investors[col])
    funds_rewritten = rewrite_defaults(funds.copy())
    for col in _FUND_CAT:
        if col in funds_rewritten.columns:
            encoders[col] = fit_ordinal(funds_rewritten[col])
    return encoders


# ─────────────────────── Default-rewriting + raw geo_match ────────────

def rewrite_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Replace defaulted fund categoricals with a `__default__` sentinel.

    LightGBM treats `__default__` as a real category and can split on it;
    leaving the defaults as "Buyout" / "Diversified" / "US" would collide
    with genuine values of those strings.
    """
    for col, src_col in _FUND_SOURCE_COLS.items():
        if col in df.columns and src_col in df.columns:
            mask = df[src_col].astype(str) == "default"
            df.loc[mask, col] = "__default__"
    return df


def _size_fit_scalar(bite_min: float, bite_max: float, target_size: float) -> float:
    """1.0 when target_size is inside [min, max], 0 when clearly outside.
    Uses a smooth falloff so the model can learn partial fits. NaN-safe."""
    if pd.isna(target_size) or target_size <= 0:
        return 0.0
    if pd.isna(bite_min) and pd.isna(bite_max):
        return 0.0
    lo = 0.0 if pd.isna(bite_min) else float(bite_min)
    hi = float("inf") if pd.isna(bite_max) else float(bite_max)
    if lo <= target_size <= hi:
        return 1.0
    if target_size < lo:
        return max(0.0, 1.0 - (lo - target_size) / max(lo, 1.0))
    return max(0.0, 1.0 - (target_size - hi) / max(hi, 1.0))


# ─────────────────────── Main feature builder ─────────────────────────

def build_features(
    pairs: pd.DataFrame,
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    encoders: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Join LP + fund features onto each (investor_id, fund_id) pair,
    compute `geo_match` / `size_fit` from RAW strings/numbers, then apply
    ordinal encoders.

    `geo_match` is derived BEFORE encoding because `region` and
    `geography` use separate encoders — so comparing their post-encoded
    integers would always-false. Deriving from raw strings gives the
    ranker a real signal.

    Returns a DataFrame where the canonical `feature_cols()` subset is
    guaranteed present. Columns missing from the inputs default to 0.
    """
    df = pairs.merge(investors, on="investor_id", how="left").merge(
        funds, on="fund_id", how="left",
    )
    df = rewrite_defaults(df)

    # geo_match from raw strings (both sides stringified + nan-guarded).
    region_raw = df.get("region", pd.Series([np.nan] * len(df))).astype(str)
    geo_raw = df.get("geography", pd.Series([np.nan] * len(df))).astype(str)
    geo_match = (
        (region_raw == geo_raw)
        & (region_raw != "nan")
        & (geo_raw != "nan")
    ).astype("int32")

    for col in _LP_CAT + _FUND_CAT:
        if col in df.columns and col in encoders:
            df[col] = apply_ordinal(df[col], encoders[col])

    df["size_fit"] = [
        _size_fit_scalar(bm, bx, ts)
        for bm, bx, ts in zip(
            df.get("typical_bite_min", pd.Series([np.nan] * len(df))).tolist(),
            df.get("typical_bite_max", pd.Series([np.nan] * len(df))).tolist(),
            df.get("target_size_usd_millions", pd.Series([np.nan] * len(df))).tolist(),
        )
    ]
    df["geo_match"] = geo_match.to_numpy()
    return df


def align_matrix(df: pd.DataFrame, feat_cols: Iterable[str]) -> pd.DataFrame:
    """Reindex to training-time column order, zero-fill any missing."""
    return df.reindex(columns=list(feat_cols)).fillna(0)
