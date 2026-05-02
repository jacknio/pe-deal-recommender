"""Arizona SRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_arizona_srs import (
    ArizonaSRSScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_arizona_srs_parser_extracts_known_row():
    """Fixture table mimicking Arizona SRS Investment Committee PE report format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "Multiple"],
        ["Genstar Capital Partners X", "2020", "$100,000,000", "$80,000,000", "$20,000,000", "$110,000,000", "15.2%", "1.63x"],
        ["HGGC Fund IV", "2021", "$75,000,000", "$50,000,000", "$5,000,000", "$65,000,000", "11.8%", "1.40x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Genstar Capital Partners X"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(100_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.152)
    assert rows[0]["investment_multiple"] == pytest.approx(1.63)
    assert rows[0]["lp_name"] == "Arizona SRS"


def test_arizona_srs_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "Multiple"],
        ["Total Private Equity", "", "$8,000,000,000", "", "", "", "", ""],
        ["Riverside Company Fund VIII", "2022", "$50,000,000", "$25,000,000", "$0", "$28,000,000", "7.5%", "1.12x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_arizona_srs_parser_handles_na():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "Multiple"],
        ["Secondary Direct Fund 2024", "2024", "$50,000,000", "$5,000,000", "$0", "$5,200,000", "N/A", "N/A"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_parse_currency_arizona():
    assert _parse_currency("$100,000,000") == pytest.approx(100_000_000.0)
    assert math.isnan(_parse_currency(""))
    assert math.isnan(_parse_currency(None))


def test_parse_irr_arizona():
    assert _parse_irr("15.2%") == pytest.approx(0.152)
    assert math.isnan(_parse_irr("N/A"))


def test_parse_multiple_arizona():
    assert _parse_multiple("1.63x") == pytest.approx(1.63)
    assert math.isnan(_parse_multiple("-"))


def test_arizona_srs_scraper_constructs(tmp_path: Path):
    s = ArizonaSRSScraper(output_dir=tmp_path)
    assert s.name == "arizona_srs"
    assert s.lp_name == "Arizona SRS"


def test_arizona_srs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = ArizonaSRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)
