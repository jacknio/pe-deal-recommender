"""Eight LP archetype definitions with numeric constraints + samplers.

Archetype counts sum to 100 (the target synthetic LP count).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random


# ---------------------------------------------------------------------------
# Archetype schema
# ---------------------------------------------------------------------------


@dataclass
class Archetype:
    name: str                      # matches an `_LP_SUFFIXES` key class
    count: int                     # how many LPs of this type to generate
    lp_type: str                   # value for investors.csv::type
    country_pool: list[str]
    region_weights: dict[str, float]
    risk_profile: str
    aum_range: tuple[float, float]        # AUM in $M
    bite_pct_range: tuple[float, float]   # bite as fraction of AUM, e.g. 0.0003
    reup_prob: float                      # P(commit to Fund N+1 | committed to Fund N)
    strategy_weights: dict[str, float]    # must sum to 1.0
    geo_weights: dict[str, float]         # must sum to 1.0
    seq_preference: tuple[int, int]       # (min_seq, max_seq) the LP will touch
    disclosure_lag_range: tuple[int, int] # in months, lognormal inside
    lp_skill_sigma: float = 0.02          # Normal(0, sigma) skill latent


# Region vocabulary matches Contract v1 enum (subset of public's investor.region).
_REGIONS = ["North America", "Europe", "Asia-Pacific"]


ARCHETYPES: dict[str, Archetype] = {
    "Pension_Mega": Archetype(
        name="Pension",
        count=10,
        lp_type="Pension",
        country_pool=["USA", "CAN", "GBR", "NLD"],
        region_weights={"North America": 0.7, "Europe": 0.3, "Asia-Pacific": 0.0},
        risk_profile="Moderate",
        aum_range=(150_000, 500_000),
        bite_pct_range=(0.0003, 0.001),
        reup_prob=0.75,
        strategy_weights={
            "Buyout": 0.55, "Growth": 0.15, "Credit": 0.10,
            "Infrastructure": 0.05, "Venture": 0.05, "Secondaries": 0.05,
            "Real Estate": 0.05,
        },
        geo_weights={"US": 0.60, "North America": 0.10, "Europe": 0.20, "Global": 0.10},
        seq_preference=(3, 10),
        disclosure_lag_range=(3, 6),
    ),
    "Pension_Mid": Archetype(
        name="Pension",
        count=25,
        lp_type="Pension",
        country_pool=["USA", "CAN", "GBR", "AUS"],
        region_weights={"North America": 0.70, "Europe": 0.22, "Asia-Pacific": 0.08},
        risk_profile="Moderate",
        aum_range=(20_000, 150_000),
        bite_pct_range=(0.0005, 0.002),
        reup_prob=0.70,
        strategy_weights={
            "Buyout": 0.60, "Growth": 0.15, "Credit": 0.10,
            "Infrastructure": 0.04, "Venture": 0.05, "Secondaries": 0.04,
            "Real Estate": 0.02,
        },
        geo_weights={"US": 0.65, "North America": 0.08, "Europe": 0.20, "Global": 0.07},
        seq_preference=(4, 9),
        disclosure_lag_range=(6, 12),
    ),
    "Sovereign": Archetype(
        name="Sovereign",
        count=8,
        lp_type="Sovereign",
        country_pool=["SGP", "NOR", "ARE", "KOR", "QAT", "SAU", "CHE", "IRL"],
        region_weights={"North America": 0.10, "Europe": 0.40, "Asia-Pacific": 0.50},
        risk_profile="Moderate",
        aum_range=(200_000, 1_500_000),
        bite_pct_range=(0.0002, 0.0008),
        reup_prob=0.65,
        strategy_weights={
            "Buyout": 0.45, "Growth": 0.15, "Infrastructure": 0.10,
            "Real Estate": 0.10, "Venture": 0.05, "Credit": 0.10,
            "Secondaries": 0.05,
        },
        geo_weights={"Global": 0.30, "North America": 0.30, "Europe": 0.20, "US": 0.20},
        seq_preference=(2, 10),
        disclosure_lag_range=(6, 18),
    ),
    "Endowment": Archetype(
        name="Endowment",
        count=20,
        lp_type="Endowment",
        country_pool=["USA", "GBR", "CAN"],
        region_weights={"North America": 0.85, "Europe": 0.15, "Asia-Pacific": 0.0},
        risk_profile="Aggressive",
        aum_range=(1_000, 50_000),
        bite_pct_range=(0.001, 0.004),
        reup_prob=0.55,
        strategy_weights={
            "Buyout": 0.35, "Growth": 0.25, "Venture": 0.25,
            "Credit": 0.05, "Secondaries": 0.05, "Real Estate": 0.04,
            "Infrastructure": 0.01,
        },
        geo_weights={"US": 0.70, "North America": 0.10, "Europe": 0.15, "Global": 0.05},
        seq_preference=(1, 6),
        disclosure_lag_range=(9, 24),
    ),
    "Corporate": Archetype(
        name="Corporate",
        count=10,
        lp_type="Corporate",
        country_pool=["USA", "GBR", "JPN", "DEU"],
        region_weights={"North America": 0.70, "Europe": 0.25, "Asia-Pacific": 0.05},
        risk_profile="Conservative",
        aum_range=(5_000, 50_000),
        bite_pct_range=(0.0008, 0.0025),
        reup_prob=0.65,
        strategy_weights={
            "Buyout": 0.70, "Credit": 0.15, "Infrastructure": 0.05,
            "Real Estate": 0.04, "Growth": 0.04, "Secondaries": 0.02,
            "Venture": 0.00,
        },
        geo_weights={"US": 0.70, "North America": 0.10, "Europe": 0.15, "Global": 0.05},
        seq_preference=(5, 10),
        disclosure_lag_range=(6, 18),
    ),
    "Insurance": Archetype(
        name="Insurance",
        count=8,
        lp_type="Insurance",
        country_pool=["USA", "GBR", "DEU", "FRA"],
        region_weights={"North America": 0.60, "Europe": 0.35, "Asia-Pacific": 0.05},
        risk_profile="Conservative",
        aum_range=(50_000, 500_000),
        bite_pct_range=(0.0002, 0.001),
        reup_prob=0.60,
        strategy_weights={
            "Credit": 0.35, "Buyout": 0.50, "Infrastructure": 0.05,
            "Real Estate": 0.05, "Growth": 0.03, "Secondaries": 0.02,
            "Venture": 0.00,
        },
        geo_weights={"US": 0.60, "North America": 0.10, "Europe": 0.25, "Global": 0.05},
        seq_preference=(4, 10),
        disclosure_lag_range=(6, 12),
    ),
    "AssetManager": Archetype(
        name="AssetManager",
        count=12,
        lp_type="AssetManager",
        country_pool=["USA", "GBR", "CHE", "SGP"],
        region_weights={"North America": 0.55, "Europe": 0.30, "Asia-Pacific": 0.15},
        risk_profile="Moderate",
        aum_range=(2_000, 100_000),
        bite_pct_range=(0.002, 0.010),
        reup_prob=0.60,
        strategy_weights={
            "Buyout": 0.40, "Growth": 0.20, "Secondaries": 0.15,
            "Credit": 0.10, "Venture": 0.10, "Real Estate": 0.03,
            "Infrastructure": 0.02,
        },
        geo_weights={"US": 0.55, "Global": 0.15, "Europe": 0.20, "North America": 0.10},
        seq_preference=(1, 10),
        disclosure_lag_range=(9, 18),
    ),
    "FamilyOffice": Archetype(
        name="FamilyOffice",
        count=7,
        lp_type="FamilyOffice",
        country_pool=["USA", "CHE", "GBR", "SGP", "HKG"],
        region_weights={"North America": 0.60, "Europe": 0.25, "Asia-Pacific": 0.15},
        risk_profile="Aggressive",
        aum_range=(500, 20_000),
        bite_pct_range=(0.0015, 0.008),
        reup_prob=0.50,
        strategy_weights={
            "Buyout": 0.30, "Growth": 0.30, "Venture": 0.25,
            "Credit": 0.05, "Secondaries": 0.05, "Real Estate": 0.03,
            "Infrastructure": 0.02,
        },
        geo_weights={"US": 0.60, "Global": 0.15, "Europe": 0.15, "North America": 0.10},
        seq_preference=(1, 7),
        disclosure_lag_range=(12, 36),
    ),
}


def expected_lp_count() -> int:
    return sum(a.count for a in ARCHETYPES.values())


def sample_archetype_weighted(rng: random.Random, weights: dict[str, float]) -> str:
    """Draw one key from a weights dict."""
    keys = list(weights.keys())
    ws = [weights[k] for k in keys]
    total = sum(ws)
    if total <= 0:
        raise ValueError("all weights zero")
    ws = [w / total for w in ws]
    r = rng.random()
    acc = 0.0
    for k, w in zip(keys, ws):
        acc += w
        if r <= acc:
            return k
    return keys[-1]


def sample_uniform_loguniform(
    rng: random.Random, low: float, high: float
) -> float:
    """Log-uniform sample between low and high (positive)."""
    import math
    lo, hi = math.log(low), math.log(high)
    return math.exp(rng.uniform(lo, hi))


def sample_lp_row(
    archetype_key: str, arch: Archetype, rng: random.Random,
) -> dict:
    """Sample one LP's attributes from the archetype."""
    aum = sample_uniform_loguniform(rng, *arch.aum_range)
    bite_pct = rng.uniform(*arch.bite_pct_range)
    bite_mid = aum * bite_pct
    # Spread around bite_mid: min ~0.5x, max ~2.5x
    bite_min = round(bite_mid * rng.uniform(0.4, 0.7), 1)
    bite_max = round(bite_mid * rng.uniform(1.5, 3.0), 1)
    country = rng.choice(arch.country_pool)
    region = sample_archetype_weighted(rng, arch.region_weights)
    lp_skill = rng.gauss(0.0, arch.lp_skill_sigma)
    return {
        "aum_usd_millions": round(aum, 1),
        "typical_bite_min": bite_min,
        "typical_bite_max": bite_max,
        "country": country,
        "region": region,
        "risk_profile": arch.risk_profile,
        "type": arch.lp_type,
        "data_quality": "full",
        "archetype_key": archetype_key,
        "lp_skill": lp_skill,
    }
