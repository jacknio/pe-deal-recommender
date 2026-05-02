"""Pydantic schemas for subagent structured-output validation.

Closed-vocabulary enums match the values already present in funds.csv so
LGBM ordinal encoders don't gain new classes silently. Out-of-vocab values
are rejected at validation time. `extra="forbid"` stops subagents from
leaking unexpected fields into cache entries.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


Strategy = Literal[
    "Buyout", "Growth", "Venture", "Distressed", "Credit",
    "Real Estate", "Infrastructure", "Secondaries", "Fund-of-Funds",
    "Co-Investment",
    "Other",
]
Sector = Literal[
    "Technology", "Healthcare", "Consumer", "Industrials",
    "Financial Services", "Energy", "Diversified",
    "Services", "Real Estate", "Media", "Communications", "Software",
    "Specialty Industrials", "Franchise", "Defense",
    "Government Services", "Healthcare IT",
    "Other",
]
Geography = Literal[
    "North America", "Europe", "Asia-Pacific", "Asia",
    "Latin America", "Global", "US", "Other",
]


class BrochureExtraction(BaseModel):
    """Structured output for one Form ADV Part 2 brochure."""

    model_config = ConfigDict(extra="forbid")

    strategies: list[Strategy] = Field(default_factory=list)
    sectors: list[Sector] = Field(default_factory=list)
    geographies: list[Geography] = Field(default_factory=list)
    target_fund_size_min_usd_millions: int | None = None
    target_fund_size_max_usd_millions: int | None = None


class GPWebsiteFundDesc(BaseModel):
    """Structured output for one fund-description extraction from a GP
    website fund-landing page."""

    model_config = ConfigDict(extra="forbid")

    fund_name_best_match: str = ""
    description: str = ""
    sectors: list[Sector] = Field(default_factory=list)
    geographies: list[Geography] = Field(default_factory=list)
