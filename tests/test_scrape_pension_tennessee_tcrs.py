"""Tennessee TCRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_tennessee_tcrs import (
    TennesseeTCRSScraper,
    _extract_rows_from_table,
)


def test_tennessee_tcrs_parser_extracts_known_row():
    """Fixture table mimicking Tennessee TCRS CAFR PE partnership schedule."""
    fixture = [
        ["Partnership Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "Multiple"],
        ["Blackstone Capital Partners VIII", "2019", "$200,000,000", "$185,000,000", "$70,000,000", "$270,000,000", "18.5%", "1.84x"],
        ["Summit Partners Growth Equity X", "2020", "$100,000,000", "$75,000,000", "$15,000,000", "$110,000,000", "14.2%", "1.67x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Blackstone Capital Partners VIII"
    assert rows[0]["vintage_year"] == 2019
    assert rows[0]["capital_committed"] == pytest.approx(200_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.185)
    assert rows[0]["investment_multiple"] == pytest.approx(1.84)
    assert rows[0]["lp_name"] == "Tennessee TCRS"


def test_tennessee_tcrs_parser_skips_totals():
    fixture = [
        ["Partnership Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "Multiple"],
        ["Total Private Equity", "", "$3,000,000,000", "", "", "", "", ""],
        ["Insight Partners XII", "2021", "$75,000,000", "$50,000,000", "$5,000,000", "$65,000,000", "10.8%", "1.40x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Insight Partners XII"


def test_tennessee_tcrs_scraper_constructs(tmp_path: Path):
    s = TennesseeTCRSScraper(output_dir=tmp_path)
    assert s.name == "tennessee_tcrs"
    assert s.lp_name == "Tennessee TCRS"


def test_tennessee_tcrs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = TennesseeTCRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(80)],
        "vintage_year": [2012 + (i % 12) for i in range(80)],
    })
    s.contract().validate(df)
