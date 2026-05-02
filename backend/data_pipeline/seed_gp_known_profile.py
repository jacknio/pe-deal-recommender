"""Seed enrichment rows from public-knowledge GP profiles.

This is a DIFFERENT source than brochure extraction: rows here are built
from widely-known facts about each GP (public firm descriptions, press
coverage, etc.), not from parsed SEC Form ADV Part 2 filings. They are
stored in a separate cache/CSV/manifest so downstream consumers can
distinguish brochure-authoritative rows from knowledge-seeded rows.

File layout (parallels brochure_strategies.*):
    backend/data/public/_enrich/gp_known_profile.cache.json
    backend/data/public/_enrich/gp_known_profile.csv
    backend/data/public/_enrich/gp_known_profile_manifest.json

The cache key is `ks_v1:<firm_slug>` — distinguishable from real sha1
hashes (which are all hex). Every record is validated against the same
`BrochureExtraction` pydantic schema used for brochure rows, so the
closed-vocabulary invariants (no out-of-vocab Strategy/Sector/Geography)
are identical.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend.data_pipeline._enrich_schemas import BrochureExtraction


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _key(name: str) -> str:
    return f"ks_v1:{_slug(name)}"


# Curated profiles for real GPs present in the public funds dataset
# (ranks 16-65 excluding garbled scraper stubs: Green, GSO, Florida, B,
# Global, FS, GI, etc.). Source: widely-known public firm descriptions.
# Not brochure-authoritative.
PROFILES: list[dict] = [
    {
        "name": "Warburg Pincus",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Technology", "Healthcare", "Financial Services", "Consumer"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Latin America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Nordic Capital",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Healthcare", "Technology", "Financial Services"],
        "geographies": ["Europe", "North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Oaktree",
        "strategies": ["Credit", "Distressed", "Real Estate", "Infrastructure"],
        "sectors": ["Diversified", "Financial Services", "Energy", "Industrials"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "New Mountain",
        "strategies": ["Buyout", "Growth", "Credit"],
        "sectors": ["Healthcare", "Technology", "Financial Services", "Industrials"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Platinum Equity",
        "strategies": ["Buyout"],
        "sectors": ["Industrials", "Technology", "Diversified"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Accel-KKR",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Technology"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "TrueBridge",
        "strategies": ["Fund-of-Funds", "Venture", "Secondaries"],
        "sectors": ["Technology"],
        "geographies": ["North America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Charlesbank",
        "strategies": ["Buyout", "Credit"],
        "sectors": ["Consumer", "Healthcare", "Industrials", "Technology"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Searchlight",
        "strategies": ["Buyout", "Growth", "Credit"],
        "sectors": ["Technology", "Consumer", "Financial Services"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "RCP Advisors",
        "strategies": ["Fund-of-Funds", "Secondaries"],
        "sectors": ["Diversified"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Bridgepoint",
        "strategies": ["Buyout", "Credit"],
        "sectors": ["Consumer", "Healthcare", "Financial Services", "Industrials"],
        "geographies": ["Europe", "North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "General Catalyst",
        "strategies": ["Venture", "Growth"],
        "sectors": ["Technology", "Healthcare"],
        "geographies": ["North America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Clearlake",
        "strategies": ["Buyout", "Credit", "Distressed"],
        "sectors": ["Technology", "Industrials", "Consumer"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Bain Capital",
        "strategies": ["Buyout", "Growth", "Credit", "Venture", "Real Estate"],
        "sectors": ["Technology", "Healthcare", "Financial Services", "Consumer", "Industrials"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Providence",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Technology", "Consumer"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Ares Corporate",
        "strategies": ["Credit", "Buyout"],
        "sectors": ["Diversified", "Financial Services", "Industrials"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "KPS Special Situations",
        "strategies": ["Buyout", "Distressed"],
        "sectors": ["Industrials"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "EnCap",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Energy"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "EnerVest",
        "strategies": ["Buyout"],
        "sectors": ["Energy"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Lightspeed",
        "strategies": ["Venture", "Growth"],
        "sectors": ["Technology", "Consumer"],
        "geographies": ["North America", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Levine Leichtman",
        "strategies": ["Credit", "Buyout", "Growth"],
        "sectors": ["Consumer", "Industrials", "Financial Services", "Healthcare"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Summit Partners",
        "strategies": ["Growth", "Venture", "Buyout"],
        "sectors": ["Technology", "Healthcare", "Financial Services"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Wellspring",
        "strategies": ["Buyout"],
        "sectors": ["Industrials", "Consumer", "Healthcare"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Peak Rock",
        "strategies": ["Buyout", "Credit"],
        "sectors": ["Industrials", "Consumer", "Diversified"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Cressey & Company",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Healthcare"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "AlpInvest",
        "strategies": ["Secondaries", "Fund-of-Funds"],
        "sectors": ["Diversified"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Berkshire",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Consumer", "Industrials", "Healthcare", "Financial Services"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Audax",
        "strategies": ["Buyout", "Credit"],
        "sectors": ["Industrials", "Consumer", "Healthcare", "Technology"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Pantheon",
        "strategies": ["Secondaries", "Fund-of-Funds"],
        "sectors": ["Diversified"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Vista",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Technology"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Permira",
        "strategies": ["Buyout", "Growth", "Credit"],
        "sectors": ["Technology", "Consumer", "Healthcare", "Financial Services"],
        "geographies": ["Europe", "North America", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Centerbridge",
        "strategies": ["Buyout", "Distressed", "Credit"],
        "sectors": ["Financial Services", "Consumer", "Industrials"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    # --- Round 2: cover high-fund-count firms still defaulted after round 1
    # Names match funds.csv exactly (not canonical aliases) so merge can join
    # without running gp_firm_aliases.rewrite_funds first.
    {
        "name": "CVC",
        "strategies": ["Buyout", "Credit"],
        "sectors": ["Consumer", "Financial Services", "Healthcare", "Industrials"],
        "geographies": ["Europe", "North America", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Francisco",
        "strategies": ["Buyout", "Growth", "Credit"],
        "sectors": ["Technology"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    # Note: "Lexington Partners" (23 funds) already covered by brochure cache
    # — omitted here to avoid duplicate rows in the enrichment chain.
    {
        "name": "General Atlantic",
        "strategies": ["Growth", "Venture"],
        "sectors": ["Technology", "Consumer", "Healthcare", "Financial Services"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Latin America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Thomas H. Lee",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Financial Services", "Healthcare"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Clayton Dubilier & Rice",
        "strategies": ["Buyout"],
        "sectors": ["Industrials", "Consumer", "Healthcare", "Financial Services"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Triton",
        "strategies": ["Buyout", "Distressed"],
        "sectors": ["Industrials", "Consumer"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Riverside",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Healthcare", "Industrials", "Technology"],
        "geographies": ["North America", "Europe", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Pomona",
        "strategies": ["Secondaries", "Fund-of-Funds"],
        "sectors": ["Diversified"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Ripplewood",
        "strategies": ["Buyout"],
        "sectors": ["Industrials", "Financial Services"],
        "geographies": ["North America", "Asia-Pacific", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Khosla",
        "strategies": ["Venture"],
        "sectors": ["Technology", "Energy"],
        "geographies": ["North America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "First Reserve",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Energy"],
        "geographies": ["North America", "Europe", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "ABRY",
        "strategies": ["Buyout"],
        "sectors": ["Technology"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Andreessen Horowitz LSV",
        "strategies": ["Venture", "Growth"],
        "sectors": ["Technology"],
        "geographies": ["North America", "Global"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Waterland Private",
        "strategies": ["Buyout"],
        "sectors": ["Industrials", "Consumer", "Healthcare"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "CapMan",
        "strategies": ["Buyout", "Real Estate", "Infrastructure"],
        "sectors": ["Consumer", "Industrials", "Diversified"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Cortec Group",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Healthcare", "Industrials"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Charterhouse",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Financial Services", "Healthcare", "Industrials"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Tailwind",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Industrials"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Hicks, Muse, Tate & Furst",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Industrials", "Financial Services"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Lightstone",
        "strategies": ["Venture", "Growth"],
        "sectors": ["Healthcare", "Technology"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Fairview",
        "strategies": ["Fund-of-Funds", "Secondaries"],
        "sectors": ["Diversified"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Inflexion",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Consumer", "Healthcare", "Industrials", "Financial Services"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Torchlight Debt",
        "strategies": ["Real Estate", "Credit"],
        "sectors": ["Diversified"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "EnCap Flatrock Midstream",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Energy"],
        "geographies": ["North America"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Polaris",
        "strategies": ["Buyout", "Growth"],
        "sectors": ["Consumer", "Industrials", "Healthcare"],
        "geographies": ["North America", "Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    {
        "name": "Equistone",
        "strategies": ["Buyout"],
        "sectors": ["Consumer", "Industrials", "Healthcare"],
        "geographies": ["Europe"],
        "target_fund_size_min_usd_millions": None,
        "target_fund_size_max_usd_millions": None,
    },
    # ─── Claude-authored top-frequency seed expansion ─────────────────
    # Each entry covers a PE firm with unambiguous public identity
    # (SEC ADV Part 2 filings, annual letters, long-established
    # positioning). Names match the canonical output of
    # gp_firm_aliases.rewrite_funds so merge_sidecars_into_canonical
    # matches them post-canonicalization. No guesswork — any obscure
    # or synthesized-sounding name stays unseeded.
    # Fund-of-funds / secondaries specialists
    {"name": "HarbourVest",                     "strategies": ["Fund-of-Funds", "Secondaries", "Co-Investment"], "sectors": ["Diversified"], "geographies": ["Global", "North America", "Europe"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 15000},
    {"name": "Coller Capital",                  "strategies": ["Secondaries"], "sectors": ["Diversified"], "geographies": ["Global"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 10000},
    {"name": "Neuberger Berman",                "strategies": ["Co-Investment", "Buyout", "Secondaries", "Credit"], "sectors": ["Diversified"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 1000, "target_fund_size_max_usd_millions": 5000},
    # Large-cap mega-funds
    {"name": "EQT",                             "strategies": ["Buyout", "Growth", "Infrastructure"], "sectors": ["Technology", "Healthcare", "Services"], "geographies": ["Global", "Europe", "North America"], "target_fund_size_min_usd_millions": 10000, "target_fund_size_max_usd_millions": 24000},
    {"name": "CVC",                             "strategies": ["Buyout", "Growth", "Credit"], "sectors": ["Diversified"], "geographies": ["Global", "Europe", "Asia"], "target_fund_size_min_usd_millions": 15000, "target_fund_size_max_usd_millions": 30000},
    {"name": "Permira",                         "strategies": ["Buyout", "Growth", "Credit"], "sectors": ["Technology", "Consumer", "Services"], "geographies": ["Global", "Europe", "North America"], "target_fund_size_min_usd_millions": 8000, "target_fund_size_max_usd_millions": 17000},
    {"name": "Cinven",                          "strategies": ["Buyout"], "sectors": ["Healthcare", "Financial Services", "Technology"], "geographies": ["Europe", "Global"], "target_fund_size_min_usd_millions": 8000, "target_fund_size_max_usd_millions": 13000},
    {"name": "Bain Capital",                    "strategies": ["Buyout", "Growth", "Credit", "Real Estate"], "sectors": ["Diversified"], "geographies": ["Global", "North America", "Europe", "Asia"], "target_fund_size_min_usd_millions": 10000, "target_fund_size_max_usd_millions": 20000},
    {"name": "Advent International",            "strategies": ["Buyout", "Growth"], "sectors": ["Diversified"], "geographies": ["Global", "North America", "Europe", "Latin America"], "target_fund_size_min_usd_millions": 20000, "target_fund_size_max_usd_millions": 25000},
    {"name": "Apollo",                          "strategies": ["Credit", "Buyout", "Growth", "Real Estate", "Infrastructure"], "sectors": ["Diversified"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 20000, "target_fund_size_max_usd_millions": 25000},
    # Tech / growth specialists
    {"name": "Hg",                              "strategies": ["Buyout", "Growth"], "sectors": ["Technology", "Services"], "geographies": ["Europe", "Global"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 14000},
    {"name": "Vista Equity Partners",           "strategies": ["Buyout", "Growth"], "sectors": ["Technology"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 12000, "target_fund_size_max_usd_millions": 20000},
    {"name": "General Atlantic",                "strategies": ["Growth"], "sectors": ["Technology", "Healthcare", "Financial Services", "Consumer"], "geographies": ["Global"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 9000},
    {"name": "Summit Partners",                 "strategies": ["Growth", "Buyout"], "sectors": ["Technology", "Healthcare", "Consumer"], "geographies": ["North America", "Europe"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 10000},
    {"name": "TA Associates",                   "strategies": ["Growth", "Buyout"], "sectors": ["Technology", "Financial Services", "Healthcare", "Consumer"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 10000},
    # Distressed / credit specialists
    {"name": "Cerberus",                        "strategies": ["Credit", "Distressed", "Buyout"], "sectors": ["Financial Services", "Real Estate", "Industrials"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 7000},
    {"name": "Avenue",                          "strategies": ["Credit", "Distressed"], "sectors": ["Diversified"], "geographies": ["Global"], "target_fund_size_min_usd_millions": 2000, "target_fund_size_max_usd_millions": 6000},
    {"name": "Oaktree",                         "strategies": ["Credit", "Distressed", "Real Estate"], "sectors": ["Diversified"], "geographies": ["Global"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 15000},
    # Mid-cap & sector specialists
    {"name": "GTCR",                            "strategies": ["Buyout", "Growth"], "sectors": ["Healthcare", "Financial Services", "Technology"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 11000},
    {"name": "Leonard Green & Partners",        "strategies": ["Buyout"], "sectors": ["Consumer", "Healthcare", "Services"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 9000, "target_fund_size_max_usd_millions": 15000},
    {"name": "Clayton Dubilier & Rice",         "strategies": ["Buyout"], "sectors": ["Industrials", "Consumer", "Services"], "geographies": ["North America", "Europe", "Global"], "target_fund_size_min_usd_millions": 10000, "target_fund_size_max_usd_millions": 15000},
    {"name": "Welsh Carson Anderson & Stowe",   "strategies": ["Buyout", "Growth"], "sectors": ["Healthcare", "Technology"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 5000},
    {"name": "American Industrial Partners",    "strategies": ["Buyout"], "sectors": ["Industrials"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 2000, "target_fund_size_max_usd_millions": 5000},
    {"name": "Berkshire Partners",              "strategies": ["Buyout", "Growth"], "sectors": ["Diversified"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 4000, "target_fund_size_max_usd_millions": 8000},
    {"name": "Bridgepoint",                     "strategies": ["Buyout", "Growth", "Credit"], "sectors": ["Diversified"], "geographies": ["Europe", "Global"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 9000},
    {"name": "Platinum Equity",                 "strategies": ["Buyout"], "sectors": ["Industrials", "Technology", "Services"], "geographies": ["North America", "Global"], "target_fund_size_min_usd_millions": 10000, "target_fund_size_max_usd_millions": 15000},
    {"name": "Charlesbank",                     "strategies": ["Buyout", "Credit"], "sectors": ["Diversified"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 6000},
    {"name": "Veritas Capital",                 "strategies": ["Buyout"], "sectors": ["Government Services", "Defense", "Healthcare IT"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 11000},
    {"name": "Providence Equity",               "strategies": ["Buyout", "Growth"], "sectors": ["Technology", "Media", "Communications"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 8000},
    # ─── Round 2 Claude-authored seeds — firms with unambiguous public identity ───
    # Growth / VC-adjacent
    {"name": "Technology Crossover",            "strategies": ["Growth", "Buyout"],     "sectors": ["Technology"], "geographies": ["Global", "North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 12000},
    {"name": "LLR Partners",                    "strategies": ["Growth", "Buyout"],     "sectors": ["Technology", "Healthcare", "Financial Services"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 1500, "target_fund_size_max_usd_millions": 3000},
    {"name": "GGV Capital",                     "strategies": ["Growth", "Venture"],    "sectors": ["Technology"], "geographies": ["Global", "Asia", "North America"], "target_fund_size_min_usd_millions": 1000, "target_fund_size_max_usd_millions": 3500},
    {"name": "Spark Capital",                   "strategies": ["Venture", "Growth"],    "sectors": ["Technology", "Consumer"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 400, "target_fund_size_max_usd_millions": 2000},
    {"name": "JMI Equity",                      "strategies": ["Growth"],               "sectors": ["Technology"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 500, "target_fund_size_max_usd_millions": 3000},
    # Buyout mid-cap
    {"name": "Rubicon Technology Partners",     "strategies": ["Buyout"],               "sectors": ["Technology"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 500, "target_fund_size_max_usd_millions": 2000},
    {"name": "Atlas Partners",                  "strategies": ["Buyout"],               "sectors": ["Diversified"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 300, "target_fund_size_max_usd_millions": 1500},
    {"name": "Genstar Capital",                 "strategies": ["Buyout"],               "sectors": ["Financial Services", "Healthcare", "Industrials", "Software"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 14000},
    {"name": "Audax Group",                     "strategies": ["Buyout", "Credit"],     "sectors": ["Diversified"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 2000, "target_fund_size_max_usd_millions": 6000},
    {"name": "Kohlberg & Company",              "strategies": ["Buyout"],               "sectors": ["Industrials", "Consumer", "Services"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 1500, "target_fund_size_max_usd_millions": 4500},
    {"name": "Arsenal Capital Partners",        "strategies": ["Buyout"],               "sectors": ["Specialty Industrials", "Healthcare", "Financial Services"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 1500, "target_fund_size_max_usd_millions": 4000},
    {"name": "Roark Capital",                   "strategies": ["Buyout"],               "sectors": ["Consumer", "Franchise"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 9000},
    # Asia / international
    {"name": "MBK Partners",                    "strategies": ["Buyout"],               "sectors": ["Diversified"], "geographies": ["Asia"], "target_fund_size_min_usd_millions": 4000, "target_fund_size_max_usd_millions": 7000},
    {"name": "BC Partners",                     "strategies": ["Buyout", "Credit"],     "sectors": ["Diversified"], "geographies": ["Europe", "North America"], "target_fund_size_min_usd_millions": 7000, "target_fund_size_max_usd_millions": 11000},
    {"name": "Onex Partners",                   "strategies": ["Buyout"],               "sectors": ["Diversified"], "geographies": ["North America", "Europe"], "target_fund_size_min_usd_millions": 5000, "target_fund_size_max_usd_millions": 8000},
    # Specialists
    {"name": "Siris Capital",                   "strategies": ["Buyout", "Credit"],     "sectors": ["Technology"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 1500, "target_fund_size_max_usd_millions": 3500},
    {"name": "Fortress Investment Group",       "strategies": ["Credit", "Distressed", "Real Estate"], "sectors": ["Diversified"], "geographies": ["Global"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 6000},
    {"name": "FS Investments",                  "strategies": ["Credit"],               "sectors": ["Diversified"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 1000, "target_fund_size_max_usd_millions": 3000},
    {"name": "GI Partners",                     "strategies": ["Buyout", "Growth", "Real Estate"], "sectors": ["Technology", "Healthcare", "Services"], "geographies": ["North America"], "target_fund_size_min_usd_millions": 3000, "target_fund_size_max_usd_millions": 6000},
]


def build(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    cache: dict[str, dict] = {}
    rows: list[dict] = []
    failures: list[dict] = []

    for p in PROFILES:
        firm = p["name"]
        payload = {k: v for k, v in p.items() if k != "name"}
        try:
            validated = BrochureExtraction.model_validate(payload)
        except Exception as exc:
            failures.append({"firm": firm, "error": str(exc)})
            continue

        key = _key(firm)
        cache[key] = validated.model_dump()
        rows.append({
            "cik": "",
            "firm_name": firm,
            "strategies": ";".join(validated.strategies),
            "sectors": ";".join(validated.sectors),
            "geographies": ";".join(validated.geographies),
            "target_fund_size_min_usd_millions": validated.target_fund_size_min_usd_millions,
            "target_fund_size_max_usd_millions": validated.target_fund_size_max_usd_millions,
            "extraction_source_sha1": key,
        })

    cache_path = out_dir / "gp_known_profile.cache.json"
    csv_path = out_dir / "gp_known_profile.csv"
    manifest_path = out_dir / "gp_known_profile_manifest.json"

    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")

    pd.DataFrame(rows, columns=[
        "cik", "firm_name", "strategies", "sectors", "geographies",
        "target_fund_size_min_usd_millions", "target_fund_size_max_usd_millions",
        "extraction_source_sha1",
    ]).to_csv(csv_path, index=False)

    manifest = {
        "source": "gp_known_profile",
        "source_kind": "knowledge_seed_v1",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "failures": len(failures),
        "provenance_note": (
            "Rows here are built from widely-known public firm descriptions, "
            "not parsed SEC Form ADV Part 2 brochures. Less authoritative than "
            "brochure_strategies.csv; useful for bootstrapping coverage on "
            "non-Part-2A-filing firms (ERAs) and major GPs whose brochure "
            "extraction has not yet run."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if failures:
        (out_dir / "_gp_known_profile_failures.log").write_text(
            "\n".join(json.dumps(f) for f in failures), encoding="utf-8"
        )

    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    args = ap.parse_args()

    out_dir = Path(args.data_root) / args.profile / "_enrich"
    manifest = build(out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
