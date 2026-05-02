"""Generate synthetic GP firms + funds.

Each GP raises a series of funds over time (Fund I, II, III, ...), with
realistic cadence (2.5-4 years between closes) and size inflation.
Strategy is chosen per GP and stays mostly consistent through the lineage
(with occasional divergence — a buyout GP may launch a Credit platform).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pandas as pd

from backend.data_pipeline.synth import names, outcome_model


# Fund target size by strategy — LogNormal (mu, sigma) per quant-finance review.
TARGET_SIZE_LOGNORMAL = {
    "Buyout":         (7.3, 1.2),
    "Growth":         (6.7, 1.1),
    "Venture":        (5.7, 1.3),
    "Credit":         (7.1, 1.0),
    "Secondaries":    (7.9, 1.1),
    "Real Estate":    (7.0, 1.0),
    "Infrastructure": (7.9, 1.2),
}

# How many funds per GP, weighted distribution (most GPs are Seq I-V).
GP_SIZE_WEIGHTS = {1: 0.30, 2: 0.22, 3: 0.16, 4: 0.10, 5: 0.07, 6: 0.06, 7: 0.04, 8: 0.03, 9: 0.01, 10: 0.01}


def _sample_gp_total_funds(rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for n, w in GP_SIZE_WEIGHTS.items():
        acc += w
        if r <= acc:
            return n
    return 3


def _sample_target_size(strategy: str, sequence: int, rng: random.Random) -> float:
    """LogNormal target size with sequence-based size inflation."""
    mu, sigma = TARGET_SIZE_LOGNORMAL.get(strategy, (6.8, 1.1))
    # Sequence inflation: each fund ~1.25x previous, on average
    seq_factor = math.log(1.25) * max(0, sequence - 1)
    val = math.exp(rng.gauss(mu + seq_factor, sigma))
    # Floor at $25M — smaller than this is unrealistic for a PE fund.
    val = max(val, 25.0)
    # Round for disclosure granularity
    if val < 500:
        return round(val / 25) * 25
    if val < 5000:
        return round(val / 100) * 100
    return round(val / 500) * 500


def _sample_geography(strategy: str, rng: random.Random) -> str:
    """Geography is strategy-aware — Infrastructure tilts Global, VC tilts US, etc."""
    if strategy == "Venture":
        return rng.choices(
            ["US", "North America", "Europe", "Global"],
            weights=[0.70, 0.10, 0.10, 0.10],
        )[0]
    if strategy == "Infrastructure":
        return rng.choices(
            ["Global", "North America", "Europe", "US"],
            weights=[0.35, 0.25, 0.25, 0.15],
        )[0]
    if strategy == "Secondaries":
        return rng.choices(
            ["Global", "North America", "Europe"],
            weights=[0.60, 0.25, 0.15],
        )[0]
    # Default
    return rng.choices(
        ["US", "North America", "Europe", "Global"],
        weights=[0.55, 0.15, 0.20, 0.10],
    )[0]


def generate_funds(
    n_funds: int,
    seed: int,
    today_year: int = 2026,
) -> pd.DataFrame:
    """Produce a funds DataFrame with Contract-v1 schema.

    Strategy is sampled per-GP (not per-fund) so a GP's lineage is
    coherent. Size grows with sequence. Vintage cadence ~3 years.
    """
    rng = random.Random(seed)

    # Estimate how many GPs we need: the weighted avg funds/GP under
    # GP_SIZE_WEIGHTS is ~3.0. Add 10 % headroom.
    n_gps = int(n_funds / 3.0) + 50
    gp_pairs = names.gp_root_pool(n_gps, seed)

    funds: list[dict] = []
    gp_firm_id = 0
    fund_id = 0

    for gp_root, suffix_idx in gp_pairs:
        if len(funds) >= n_funds:
            break
        gp_name = names.gp_name_for(gp_root, suffix_idx)

        # Sample this GP's primary strategy
        primary_strategy = outcome_model.sample_strategy(rng)
        total_funds_this_gp = _sample_gp_total_funds(rng)

        # Pick a vintage cadence and starting vintage
        cadence_years = rng.uniform(2.5, 4.0)
        # Oldest vintage this GP could have started: between 1995 and today-3
        start_vintage = rng.randint(1995, max(1995, today_year - 3))

        for seq in range(1, total_funds_this_gp + 1):
            if len(funds) >= n_funds:
                break
            vintage_year = int(start_vintage + cadence_years * (seq - 1))
            if vintage_year > today_year + 1:
                break
            vintage_half = outcome_model.sample_vintage_half(rng)
            # Occasional strategy drift (~10% chance a GP launches a sister strategy)
            if seq > 1 and rng.random() < 0.10:
                strategy = outcome_model.sample_strategy(rng)
            else:
                strategy = primary_strategy
            sector = outcome_model.sample_sector(strategy, rng)
            geography = _sample_geography(strategy, rng)
            target_size = _sample_target_size(strategy, seq, rng)
            gp_pctile = outcome_model.sample_gp_percentile(seq, rng)
            series_token = names.series_token_for(strategy, seed=fund_id)
            fname = names.fund_name(gp_name, series_token, seq)

            funds.append({
                "fund_id": fund_id,
                "name": fname,
                "gp_firm_id": gp_firm_id,
                "gp_firm_name": gp_name,
                "fund_sequence_number": seq,
                "vintage_year": vintage_year,
                "vintage_half": vintage_half,
                "target_size_usd_millions": target_size,
                "strategy": strategy,
                "sector": sector,
                "geography": geography,
                "gp_track_record_irr_percentile": round(gp_pctile, 4),
                "description_text": "",  # filled by templates.py
                "ppm_text": None,
                "strategy_source": "enriched",
                "sector_source": "enriched",
                "geography_source": "enriched",
                "pfid": None,           # SEC-only semantic, must be NaN
                "gav_usd": None,
                "is_master": None,
                "master_pfid": None,
                "adv_state": None,
                "adv_country": None,
                "target_size_estimated": False,  # synthetic has "observed" values
            })
            fund_id += 1

        gp_firm_id += 1

    return pd.DataFrame(funds)
