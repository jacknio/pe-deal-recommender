"""Wisconsin SWIB scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_wisconsin_swib import (
    WisconsinSWIBScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_wisconsin_swib_parser_extracts_known_row():
    """Fixture table mimicking SWIB PE fund performance format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "Multiple"],
        ["Hellman & Friedman Capital Partners XI", "2022", "$200,000,000", "$120,000,000", "$15,000,000", "$140,000,000", "11.2%", "1.29x"],
        ["General Atlantic Fund II", "2020", "$100,000,000", "$90,000,000", "$30,000,000", "$140,000,000", "20.5%", "1.89x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Hellman & Friedman Capital Partners XI"
    assert rows[0]["vintage_year"] == 2022
    assert rows[0]["capital_committed"] == pytest.approx(200_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.112)
    assert rows[0]["investment_multiple"] == pytest.approx(1.29)
    assert rows[0]["lp_name"] == "Wisconsin SWIB"


def test_wisconsin_swib_parser_skips_portfolio_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "Multiple"],
        ["Total Private Equity Portfolio", "", "$12,000,000,000", "", "", "", "", ""],
        ["Warburg Pincus Global Growth XIII", "2019", "$150,000,000", "$135,000,000", "$45,000,000", "$195,000,000", "17.3%", "1.78x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_parse_currency_swib():
    assert _parse_currency("$200,000,000") == pytest.approx(200_000_000.0)
    assert math.isnan(_parse_currency(""))
    assert math.isnan(_parse_currency("N/M"))


def test_parse_irr_swib():
    assert _parse_irr("11.2%") == pytest.approx(0.112)
    assert math.isnan(_parse_irr("N/A"))


def test_parse_multiple_swib():
    assert _parse_multiple("1.89x") == pytest.approx(1.89)
    assert math.isnan(_parse_multiple("-"))


def test_wisconsin_swib_scraper_constructs(tmp_path: Path):
    s = WisconsinSWIBScraper(output_dir=tmp_path)
    assert s.name == "wisconsin_swib"
    assert s.lp_name == "Wisconsin SWIB"


def test_wisconsin_swib_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = WisconsinSWIBScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 14) for i in range(100)],
    })
    s.contract().validate(df)
