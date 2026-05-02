"""Illinois TRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_illinois_trs import (
    IllinoisTRSScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_illinois_trs_parser_extracts_known_row():
    """Fixture table mimicking Illinois TRS private capital portfolio format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Thoma Bravo Fund XV", "2021", "$400,000,000", "$350,000,000", "$120,000,000", "$450,000,000", "24.5%", "1.63x"],
        ["Vista Equity Partners Fund VIII", "2019", "$300,000,000", "$270,000,000", "$95,000,000", "$380,000,000", "19.8%", "1.76x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Thoma Bravo Fund XV"
    assert rows[0]["vintage_year"] == 2021
    assert rows[0]["capital_committed"] == pytest.approx(400_000_000.0)
    assert rows[0]["cash_in"] == pytest.approx(350_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.245)
    assert rows[0]["investment_multiple"] == pytest.approx(1.63)
    assert rows[0]["lp_name"] == "Illinois TRS"


def test_illinois_trs_parser_skips_aggregate_rows():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Private Equity Total", "", "$13,000,000,000", "", "", "", "", ""],
        ["TPG Partners X", "2022", "$200,000,000", "$100,000,000", "$0", "$110,000,000", "9.8%", "1.10x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "TPG Partners X"


def test_illinois_trs_parser_handles_nm_irr():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Emerging Biotech Fund 2024", "2024", "$50,000,000", "$5,000,000", "$0", "$5,100,000", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_parse_currency_illinois():
    assert _parse_currency("$400,000,000") == pytest.approx(400_000_000.0)
    assert _parse_currency("200000000") == pytest.approx(200_000_000.0)
    assert math.isnan(_parse_currency(None))
    assert math.isnan(_parse_currency("N/A"))


def test_parse_irr_illinois():
    assert _parse_irr("24.5%") == pytest.approx(0.245)
    assert _parse_irr("-5.0%") == pytest.approx(-0.05)
    assert math.isnan(_parse_irr("N/M"))


def test_parse_multiple_illinois():
    assert _parse_multiple("1.63x") == pytest.approx(1.63)
    assert _parse_multiple("2.50") == pytest.approx(2.50)
    assert math.isnan(_parse_multiple(""))


def test_illinois_trs_scraper_constructs(tmp_path: Path):
    s = IllinoisTRSScraper(output_dir=tmp_path)
    assert s.name == "illinois_trs"
    assert s.lp_name == "Illinois TRS"


def test_illinois_trs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = IllinoisTRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(200)],
        "vintage_year": [2010 + (i % 15) for i in range(200)],
    })
    s.contract().validate(df)
