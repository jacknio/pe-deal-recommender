"""Schema contract tests for the investor / deal / interaction CSVs.

Fails fast if a CSV is missing required columns. Documents the schema the
rest of the application relies on.
"""
from pathlib import Path

import pandas as pd
import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "backend" / "data"

INVESTOR_REQUIRED = {
    "investorId", "name", "type", "region", "risk",
    "min_investment", "max_investment", "experience_years", "portfolio_size",
}

DEAL_REQUIRED = {
    "dealId", "name", "gp_name", "sector", "stage", "region",
    "deal_size", "revenue_multiple", "growth_rate", "profitability",
    "team_experience", "market_size", "vintage_year", "fund_family",
    "gp_track_record", "size_bucket", "geography",
}

INTERACTION_REQUIRED = {"investorId", "dealId", "timestamp"}

INVESTOR_TYPES = {"Pension", "SovereignWealth", "Endowment",
                  "FamilyOffice", "Insurance", "FundOfFunds"}
DEAL_SECTORS = {"Technology", "Healthcare", "Finance", "Energy",
                "Consumer", "Industrials", "RealEstate"}
SIZE_BUCKETS = {"small", "mid", "large"}


def _load(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not present yet")
    return pd.read_csv(path)


def test_investors_schema():
    df = _load("investors.csv")
    missing = INVESTOR_REQUIRED - set(df.columns)
    assert not missing, f"investors.csv missing columns: {missing}"
    assert df["investorId"].is_unique, "investorId must be unique"
    bad_types = set(df["type"].unique()) - INVESTOR_TYPES
    assert not bad_types, f"investors.csv has unexpected types: {bad_types}"


def test_deals_schema():
    df = _load("deals.csv")
    missing = DEAL_REQUIRED - set(df.columns)
    assert not missing, f"deals.csv missing columns: {missing}"
    assert df["dealId"].is_unique, "dealId must be unique"
    bad_sectors = set(df["sector"].unique()) - DEAL_SECTORS
    assert not bad_sectors, f"deals.csv has unexpected sectors: {bad_sectors}"
    bad_buckets = set(df["size_bucket"].unique()) - SIZE_BUCKETS
    assert not bad_buckets, f"deals.csv has unexpected size_bucket values: {bad_buckets}"
    gtr = df["gp_track_record"]
    assert (gtr.between(0.0, 1.0) | gtr.isna()).all(), "gp_track_record out of [0, 1]"


def test_interactions_schema():
    df = _load("interactions.csv")
    missing = INTERACTION_REQUIRED - set(df.columns)
    assert not missing, f"interactions.csv missing columns: {missing}"


def test_interactions_reference_valid_ids():
    investors = _load("investors.csv")
    deals = _load("deals.csv")
    interactions = _load("interactions.csv")
    bad_inv = set(interactions["investorId"]) - set(investors["investorId"])
    bad_deal = set(interactions["dealId"]) - set(deals["dealId"])
    assert not bad_inv, f"interactions reference missing investors: {sorted(bad_inv)[:5]}"
    assert not bad_deal, f"interactions reference missing deals: {sorted(bad_deal)[:5]}"


def test_investors_csv_has_data_quality_country_region():
    import pandas as pd
    from pathlib import Path
    path = Path("backend/data/public/investors.csv")
    df = pd.read_csv(path)
    for col in ("data_quality", "country", "region"):
        assert col in df.columns, f"missing column: {col}"
    # Tier must be in the fixed vocabulary
    assert set(df["data_quality"].unique()).issubset({"full", "partial", "thin"})
    # Every LP must carry a 3-letter country code
    assert df["country"].str.match(r"^[A-Z]{3}$").all()
    # Region must be in the fixed vocabulary
    assert set(df["region"].unique()).issubset(
        {"North America", "Europe", "Asia-Pacific"}
    )
