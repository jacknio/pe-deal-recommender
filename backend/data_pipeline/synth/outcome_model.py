"""Outcome model for synthetic (LP, fund) interactions.

Encodes the quant-finance-review rules:
  * status | vintage_age
  * hold_years | status, vintage
  * base_IRR = mu_strategy + delta_vintage + phi_GP_percentile + psi_LP_skill + N(0, sigma_strategy)
  * j-curve override for Active funds with age < 4 years
  * multiple mechanically derived from (1+IRR)^hold_years + lognormal noise
  * clamps: IRR in [-0.5, 3.0], multiple in [0, 15]
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Strategy-level return parameters (quant-finance calibrated)
# ---------------------------------------------------------------------------

# μ and σ for each strategy's annualized realized IRR distribution.
STRATEGY_RETURN_PARAMS: dict[str, tuple[float, float]] = {
    "Buyout":         (0.14, 0.12),
    "Growth":         (0.17, 0.18),
    "Venture":        (0.05, 0.15),   # base; power-law mixture added in sampler
    "Credit":         (0.09, 0.06),
    "Secondaries":    (0.13, 0.08),
    "Real Estate":    (0.11, 0.14),
    "Infrastructure": (0.10, 0.07),
}

# Vintage IRR adjustment — median effect, added to base sampled IRR.
VINTAGE_DELTA: dict[int, float] = {}
for y in range(2006, 2009): VINTAGE_DELTA[y] = -0.03     # GFC overhang
for y in range(2009, 2013): VINTAGE_DELTA[y] = +0.05     # post-GFC best decade
for y in range(2013, 2016): VINTAGE_DELTA[y] = +0.02
for y in range(2016, 2019): VINTAGE_DELTA[y] =  0.00
for y in range(2019, 2021): VINTAGE_DELTA[y] = -0.01
VINTAGE_DELTA[2021] = -0.04                              # peak multiples, rate shock
for y in range(2022, 2027): VINTAGE_DELTA[y] = -0.02

# Vintage-half tiny effect — H2 raises are more rushed.
VINTAGE_HALF_DELTA = {"H1": +0.005, "H2": -0.005}

# Strategy target-mix for synthetic — rebalanced from real 91% Buyout.
STRATEGY_MIX: dict[str, float] = {
    "Buyout": 0.50, "Growth": 0.18, "Venture": 0.12, "Credit": 0.08,
    "Secondaries": 0.06, "Real Estate": 0.04, "Infrastructure": 0.02,
}

# Sector target-mix per strategy.
SECTOR_MIX_BY_STRATEGY: dict[str, dict[str, float]] = {
    "Buyout": {
        "Diversified": 0.50, "Technology": 0.20, "Consumer": 0.10,
        "Healthcare": 0.08, "Industrials": 0.06, "Financial Services": 0.04,
        "Energy": 0.02,
    },
    "Growth": {
        "Technology": 0.55, "Healthcare": 0.20, "Consumer": 0.10,
        "Financial Services": 0.08, "Diversified": 0.07,
    },
    "Venture": {
        "Technology": 0.70, "Healthcare": 0.20, "Consumer": 0.05,
        "Diversified": 0.05,
    },
    "Credit": {
        "Diversified": 0.70, "Industrials": 0.10, "Financial Services": 0.10,
        "Technology": 0.05, "Energy": 0.05,
    },
    "Secondaries": {"Diversified": 1.00},
    "Real Estate": {"Diversified": 1.00},
    "Infrastructure": {
        "Energy": 0.40, "Industrials": 0.30, "Diversified": 0.30,
    },
}

# Status transition thresholds: age -> (Active, Exited, WrittenOff) probs.
STATUS_BY_AGE = [
    (5,  (1.00, 0.00, 0.00)),
    (12, (0.85, 0.10, 0.05)),
    (99, (0.25, 0.70, 0.05)),
]

# Hold-years mean by status.
HOLD_YEARS_MU = {"Active": 4.0, "Exited": 8.0, "Written Off": 6.0}


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def sample_status(vintage_year: int, today_year: int, rng: random.Random) -> str:
    age = max(today_year - vintage_year, 0)
    for threshold, (a, e, w) in STATUS_BY_AGE:
        if age <= threshold:
            r = rng.random()
            if r < a: return "Active"
            if r < a + e: return "Exited"
            return "Written Off"
    return "Exited"


def sample_hold_years(status: str, rng: random.Random) -> float:
    mu = HOLD_YEARS_MU.get(status, 6.0)
    # Truncated normal, sigma 2.0, clamped to [3, 13]
    for _ in range(10):
        h = rng.gauss(mu, 2.0)
        if 3.0 <= h <= 13.0:
            return h
    return mu


def phi_from_percentile(pctile: float) -> float:
    """Linear GP-quality mapping: percentile in [0,1] -> IRR boost in [-0.10, +0.10]."""
    return (pctile - 0.5) * 0.20


def sample_base_irr(
    strategy: str,
    vintage_year: int,
    vintage_half: str,
    gp_pctile: float,
    lp_skill: float,
    rng: random.Random,
) -> float:
    mu, sigma = STRATEGY_RETURN_PARAMS.get(strategy, (0.12, 0.15))
    delta = VINTAGE_DELTA.get(vintage_year, 0.0) + VINTAGE_HALF_DELTA.get(vintage_half, 0.0)
    phi = phi_from_percentile(gp_pctile)
    # Venture power-law mixture: 30% chance of fat-tail upside
    base = rng.gauss(mu + delta + phi + lp_skill, sigma)
    if strategy == "Venture" and rng.random() < 0.30:
        base += rng.lognormvariate(math.log(0.20), 0.6) - 0.15  # heavy right tail
    return base


def sample_interaction_outcome(
    strategy: str,
    vintage_year: int,
    vintage_half: str,
    gp_pctile: float,
    lp_skill: float,
    today_year: int,
    rng: random.Random,
) -> dict:
    """Return (status, hold_years, realized_irr, realized_multiple)."""
    status = sample_status(vintage_year, today_year, rng)
    hold_years = sample_hold_years(status, rng)
    age = max(today_year - vintage_year, 0)

    if status == "Active" and age < 4:
        # J-curve override: regardless of underlying quality
        irr = rng.gauss(-0.05, 0.08)
        mult = rng.gauss(0.95, 0.15)
    else:
        irr = sample_base_irr(
            strategy, vintage_year, vintage_half, gp_pctile, lp_skill, rng,
        )
        # Clamp irr BEFORE exponentiation. 1.5 (150% IRR) is above real-world
        # top-quartile PE performance and keeps the mechanical multiple in a
        # range consistent with the 15x multiple cap enforced later (review
        # finding M2 — preserves IRR/multiple consistency; previously a
        # capped IRR=3 with hold_years=13 produced a 6.7e7 multiple that
        # was then truncated to 15, decoupling the pair).
        irr = max(-0.99, min(1.5, irr))
        mult = (1.0 + irr) ** hold_years * math.exp(rng.gauss(0.0, 0.08))

    irr = max(-0.5, min(1.5, irr))
    mult = max(0.0, min(15.0, mult))
    # Active + age < 5: commonly multiple/IRR are null (not yet reported)
    report_prob = 1.0 if status != "Active" else (0.70 if age >= 5 else 0.30)
    if rng.random() > report_prob:
        irr_out = None
        mult_out = None
    else:
        irr_out = round(irr, 4)
        mult_out = round(mult, 3)

    return {
        "status": status,
        "hold_years": round(hold_years, 2),
        "realized_irr": irr_out,
        "realized_multiple": mult_out,
    }


def sample_strategy(rng: random.Random) -> str:
    """Sample strategy from the rebalanced mix."""
    r = rng.random()
    acc = 0.0
    for s, p in STRATEGY_MIX.items():
        acc += p
        if r <= acc:
            return s
    return "Buyout"


def sample_sector(strategy: str, rng: random.Random) -> str:
    mix = SECTOR_MIX_BY_STRATEGY.get(strategy, {"Diversified": 1.0})
    r = rng.random()
    acc = 0.0
    for sec, p in mix.items():
        acc += p
        if r <= acc:
            return sec
    return "Diversified"


def sample_vintage_year(rng: random.Random, today_year: int = 2026) -> int:
    """Weighted sample — 2019-2023 heavy (recent activity), 2008 dip, etc."""
    # Empirically-shaped weights covering 1995..2026
    weights = {}
    for y in range(1995, today_year + 1):
        # Recent years heavier; older years taper
        age = today_year - y
        w = math.exp(-0.05 * age)
        if y in (2008, 2009, 2020):
            w *= 0.6
        weights[y] = w
    total = sum(weights.values())
    r = rng.random()
    acc = 0.0
    for y, w in weights.items():
        acc += w / total
        if r <= acc:
            return y
    return today_year - 1


def sample_vintage_half(rng: random.Random) -> str:
    return "H1" if rng.random() < 0.55 else "H2"


def sample_gp_percentile(seq_num: int, rng: random.Random) -> float:
    """GP quality percentile conditional on sequence number.

    Seq I:       Uniform(0, 1) — first-time funds have widest variance
    Seq II-III:  Loose persistence around 0.5, sigma 0.2
    Seq IV-VI:   Peak median (+0.05), sigma 0.18
    Seq VII+:    Regress toward 0.5, tighten; size-inflation drag
    """
    if seq_num <= 1:
        return rng.random()
    if seq_num <= 3:
        return max(0.01, min(0.99, rng.gauss(0.5, 0.20)))
    if seq_num <= 6:
        return max(0.01, min(0.99, rng.gauss(0.55, 0.18)))
    drag = 0.03 * max(0, seq_num - 6)
    return max(0.01, min(0.99, rng.gauss(0.50 - drag, 0.15)))
