"""Fit empirical distributions on the cleaned gold tier for sanity-check
and any bootstrap sampling that prefers empirical marginals over the
quant-finance-designed parametric defaults.

Most sampling uses the parametric model in `outcome_model.py` (strategy
μ/σ, vintage deltas). This module is for:
  * target_size log-normal parameters per strategy (data-fit)
  * vintage-year empirical frequency (for cadence sampling)
  * fund_sequence empirical distribution per strategy
  * the (strategy, LP_type) contingency table with Dirichlet smoothing
    — but only if an observable LP_type axis exists in the public data
    (currently only Pension + Sovereign, so smoothing is essential).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class FittedParams:
    """Empirical parameters fit on the cleaned gold tier."""

    target_size_lognormal: dict[str, tuple[float, float]]  # strategy -> (mu, sigma)
    vintage_freq: dict[int, float]                         # vintage -> weight
    fund_seq_freq: dict[str, dict[int, float]]             # strategy -> {seq -> weight}
    realized_irr_stats: dict[str, tuple[float, float]]     # strategy -> (mean, std)
    realized_mult_stats: dict[str, tuple[float, float]]    # strategy -> (mean, std)
    irr_empirical_std: float                               # overall, for leakage-guard

    @property
    def as_dict(self) -> dict:
        return {
            "target_size_lognormal": {
                k: list(v) for k, v in self.target_size_lognormal.items()
            },
            "vintage_freq": {str(k): v for k, v in self.vintage_freq.items()},
            "fund_seq_freq": {
                s: {str(k): v for k, v in d.items()}
                for s, d in self.fund_seq_freq.items()
            },
            "realized_irr_stats": {
                k: list(v) for k, v in self.realized_irr_stats.items()
            },
            "realized_mult_stats": {
                k: list(v) for k, v in self.realized_mult_stats.items()
            },
            "irr_empirical_std": self.irr_empirical_std,
        }


def _fit_lognormal(series: pd.Series, fallback=(6.5, 1.1)) -> tuple[float, float]:
    """Fit LogNormal(mu, sigma) on positive values. Fallback for tiny n."""
    pos = series[series > 0].astype(float)
    if len(pos) < 5:
        return fallback
    log = np.log(pos)
    return float(log.mean()), float(max(log.std(), 0.2))


def fit_on_gold_tier(
    funds: pd.DataFrame, interactions: pd.DataFrame,
) -> FittedParams:
    """Fit empirical distributions on the 'gold' slice: rich-signal
    funds with observed IRR + multiple."""
    # Rich-fund filter: strictly `strategy_source == "enriched"` + real
    # vintage. Previously this used an OR with an in-vocab check that let
    # default-sourced rows slip through if their strategy happened to be
    # in the strategy enum — which every default row IS (`strategy="Buyout"`
    # is the sentinel). That fell back to the full public pool, not the
    # gold tier. "Gold tier" semantic = enrichment-confirmed signal only.
    f = funds.copy()
    f = f[f["strategy_source"] == "enriched"]
    f = f[f["vintage_year"] > 1990]

    gold_fund_ids = set(f["fund_id"])
    i = interactions.copy()
    i = i[i["fund_id"].isin(gold_fund_ids)]
    i = i.dropna(subset=["realized_irr", "realized_multiple"])

    # Attach fund strategy for per-strategy stats
    strat_map = dict(zip(f["fund_id"], f["strategy"]))
    i["strategy"] = i["fund_id"].map(strat_map)

    strategies = sorted(f["strategy"].dropna().unique())

    target_size_ln: dict[str, tuple[float, float]] = {}
    for s in strategies:
        sub = f[f["strategy"] == s]["target_size_usd_millions"]
        target_size_ln[s] = _fit_lognormal(sub)

    vintage_freq = (
        f["vintage_year"].value_counts(normalize=True).to_dict()
    )
    vintage_freq = {int(k): float(v) for k, v in vintage_freq.items()}

    fund_seq_freq: dict[str, dict[int, float]] = {}
    for s in strategies:
        sub = f[f["strategy"] == s]["fund_sequence_number"]
        vc = sub.value_counts(normalize=True).to_dict()
        fund_seq_freq[s] = {int(k): float(v) for k, v in vc.items()}

    irr_stats: dict[str, tuple[float, float]] = {}
    mult_stats: dict[str, tuple[float, float]] = {}
    for s in strategies:
        sub = i[i["strategy"] == s]
        if len(sub) < 5:
            irr_stats[s] = (0.12, 0.15)
            mult_stats[s] = (1.55, 0.8)
            continue
        irr_stats[s] = (
            float(sub["realized_irr"].mean()),
            float(max(sub["realized_irr"].std(), 0.05)),
        )
        mult_stats[s] = (
            float(sub["realized_multiple"].mean()),
            float(max(sub["realized_multiple"].std(), 0.2)),
        )

    irr_std = float(max(i["realized_irr"].std(), 0.10))

    return FittedParams(
        target_size_lognormal=target_size_ln,
        vintage_freq=vintage_freq,
        fund_seq_freq=fund_seq_freq,
        realized_irr_stats=irr_stats,
        realized_mult_stats=mult_stats,
        irr_empirical_std=irr_std,
    )


def load_cleaned_public(public_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three cleaned public CSVs."""
    inv = pd.read_csv(public_dir / "investors.csv")
    funds = pd.read_csv(public_dir / "funds.csv")
    ints = pd.read_csv(public_dir / "interactions.csv")
    return inv, funds, ints
