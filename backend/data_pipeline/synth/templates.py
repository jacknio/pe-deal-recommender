"""Template-based text synthesis for synthetic fund descriptions and LP IPS.

No LLM. Deterministic given seed + structured fields. Purpose: give the
bge-large text encoder something beyond the fund name to embed — a 2-3
sentence description built from strategy + sector + geography + size
stands in for a real PPM blurb without hallucinating entities.
"""
from __future__ import annotations

import hashlib
import random


# Synonym banks — pick deterministically from fund_id hash so the same fund
# always gets the same description across runs but different funds vary.

_STRATEGY_VERBS = {
    "Buyout": ["acquiring", "taking controlling stakes in", "buying out"],
    "Growth": ["investing in high-growth", "backing scaling", "funding expansion of"],
    "Venture": ["seeding", "investing early-stage in", "backing emerging"],
    "Credit": ["providing direct lending to", "structuring debt financing for",
               "originating private credit for"],
    "Secondaries": ["acquiring LP interests in", "purchasing secondary positions in",
                    "buying existing fund interests across"],
    "Real Estate": ["investing in real estate holdings across",
                    "acquiring commercial property in", "developing real estate in"],
    "Infrastructure": ["investing in infrastructure assets across",
                       "deploying capital into infrastructure projects in",
                       "acquiring long-lived assets in"],
}

_SECTOR_ADJ = {
    "Technology": "software and technology",
    "Healthcare": "healthcare and life sciences",
    "Consumer": "consumer products and services",
    "Industrials": "industrial",
    "Financial Services": "financial services",
    "Energy": "energy and natural resources",
    "Diversified": "diversified",
}

_GEOGRAPHY_PHRASE = {
    "US": "the United States",
    "North America": "North America",
    "Europe": "Europe",
    "Global": "global markets",
    "Asia-Pacific": "the Asia-Pacific region",
    "Latin America": "Latin America",
}

_SIZE_BUCKET = [
    (500, "small-cap"),
    (2000, "mid-market"),
    (8000, "upper-mid-market"),
    (20000, "large-cap"),
    (1_000_000, "mega-cap"),
]


def _bucket_for_size(target_size: float) -> str:
    for cap, label in _SIZE_BUCKET:
        if target_size <= cap:
            return label
    return "mega-cap"


def _seeded_choice(options: list[str], *keys) -> str:
    h = hashlib.sha256("-".join(str(k) for k in keys).encode()).hexdigest()
    return options[int(h, 16) % len(options)]


def fund_description(
    gp_name: str,
    fund_name: str,
    strategy: str,
    sector: str,
    geography: str,
    target_size: float,
    sequence: int,
    vintage_year: int,
) -> str:
    """2-3 sentence fund description from structured fields."""
    verb = _seeded_choice(
        _STRATEGY_VERBS.get(strategy, ["investing in"]),
        fund_name, "verb",
    )
    sector_adj = _SECTOR_ADJ.get(sector, sector.lower())
    geo_phrase = _GEOGRAPHY_PHRASE.get(geography, geography)
    size_bucket = _bucket_for_size(target_size)
    seq_ord = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(
        sequence, f"{sequence}th"
    )

    sent1 = (
        f"{fund_name} is a {strategy.lower()} fund focused on {verb} "
        f"{sector_adj} companies in {geo_phrase}."
    )
    sent2 = (
        f"The {size_bucket} vehicle targets approximately "
        f"${int(target_size):,} million of LP commitments."
    )
    sent3 = (
        f"It is the {seq_ord} {strategy.lower()} fund raised by "
        f"{gp_name}, with a {vintage_year} vintage."
    )
    return " ".join([sent1, sent2, sent3])


def ips_text_for_lp(
    lp_name: str,
    archetype_key: str,
    aum: float,
    top_strategies: list[str],
    region: str,
) -> str:
    """One-sentence IPS statement per LP."""
    top_str = ", ".join(top_strategies[:3])
    # PE allocation % varies by archetype
    pe_alloc = {
        "Pension_Mega": 10, "Pension_Mid": 8, "Sovereign": 8, "Endowment": 25,
        "Corporate": 5, "Insurance": 4, "AssetManager": 55, "FamilyOffice": 18,
    }.get(archetype_key, 8)
    return (
        f"{lp_name} targets approximately {pe_alloc}% of its "
        f"${int(aum):,}M AUM in private equity, with emphasis on "
        f"{top_str} strategies across {region} and global markets."
    )
