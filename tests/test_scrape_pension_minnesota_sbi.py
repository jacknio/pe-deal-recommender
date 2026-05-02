"""Minnesota SBI scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_minnesota_sbi import (
    MinnesotaSBIScraper,
    _extract_rows_from_table,
    _parse_currency_millions,
    _parse_irr,
    _parse_multiple,
)


def test_minnesota_sbi_parser_extracts_known_row():
    """Fixture table mimicking Minnesota SBI Private Markets Asset Listing format."""
    fixture = [
        ["Fund Name", "Vintage", "Commitment ($M)", "Contributions ($M)", "Distributions ($M)", "Market Value ($M)", "IRR (%)", "Multiple (TVPI)"],
        ["Advent International GPE X", "2020", "150.0", "120.0", "45.0", "180.0", "19.5%", "1.88x"],
        ["Blackstone Capital Partners IX", "2021", "100.0", "60.0", "10.0", "95.0", "12.3%", "1.75x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Advent International GPE X"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(150_000_000.0)
    assert rows[0]["cash_in"] == pytest.approx(120_000_000.0)
    assert rows[0]["cash_out"] == pytest.approx(45_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.195)
    assert rows[0]["investment_multiple"] == pytest.approx(1.88)
    assert rows[0]["lp_name"] == "Minnesota SBI"


def test_minnesota_sbi_parser_skips_subtotals():
    fixture = [
        ["Fund Name", "Vintage", "Commitment ($M)", "Contributions ($M)", "Distributions ($M)", "Market Value ($M)", "IRR (%)", "Multiple (TVPI)"],
        ["Private Equity Total", "", "5000.0", "4200.0", "2100.0", "6500.0", "15.0%", "1.90x"],
        ["Carlyle Partners VIII", "2019", "200.0", "180.0", "75.0", "250.0", "21.2%", "1.81x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Carlyle Partners VIII"


def test_minnesota_sbi_parser_handles_na_values():
    fixture = [
        ["Fund Name", "Vintage", "Commitment ($M)", "Contributions ($M)", "Distributions ($M)", "Market Value ($M)", "IRR (%)", "Multiple (TVPI)"],
        ["New Fund 2025", "2025", "75.0", "0.0", "0.0", "0.0", "N/A", "N/A"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_parse_currency_millions_sbi():
    assert _parse_currency_millions("150.0") == pytest.approx(150_000_000.0)
    assert _parse_currency_millions("$75.5") == pytest.approx(75_500_000.0)
    assert math.isnan(_parse_currency_millions("N/A"))
    assert math.isnan(_parse_currency_millions(None))


def test_parse_irr_sbi():
    assert _parse_irr("19.5%") == pytest.approx(0.195)
    assert _parse_irr("0.0%") == pytest.approx(0.0)
    assert math.isnan(_parse_irr("N/A"))


def test_parse_multiple_sbi():
    assert _parse_multiple("1.88x") == pytest.approx(1.88)
    assert _parse_multiple("1.00") == pytest.approx(1.00)
    assert math.isnan(_parse_multiple("-"))


def test_minnesota_sbi_scraper_constructs(tmp_path: Path):
    s = MinnesotaSBIScraper(output_dir=tmp_path)
    assert s.name == "minnesota_sbi"
    assert s.lp_name == "Minnesota SBI"


def test_minnesota_sbi_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = MinnesotaSBIScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(200)],
        "vintage_year": [2010 + (i % 15) for i in range(200)],
    })
    s.contract().validate(df)
