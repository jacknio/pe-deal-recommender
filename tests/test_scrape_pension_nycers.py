"""NYCERS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_nycers import (
    NYCERSScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_nycers_parser_extracts_known_row():
    """Fixture table mimicking NYCERS quarterly PE supplemental details format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Bain Capital Fund XIV", "2020", "$250,000,000", "$220,000,000", "$75,000,000", "$300,000,000", "17.8%", "1.70x"],
        ["American Industrial Partners Fund VIII", "2021", "$150,000,000", "$90,000,000", "$5,000,000", "$100,000,000", "8.2%", "1.17x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Bain Capital Fund XIV"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(250_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.178)
    assert rows[0]["investment_multiple"] == pytest.approx(1.70)
    assert rows[0]["lp_name"] == "NYCERS"


def test_nycers_parser_computes_cash_out_plus_rv():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Altaris Health Partners VI", "2022", "$100,000,000", "$60,000,000", "$10,000,000", "$70,000,000", "12.5%", "1.33x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows[0]["cash_out_plus_remaining_value"] == pytest.approx(80_000_000.0)


def test_nycers_parser_skips_portfolio_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$10,000,000,000", "", "", "", "", ""],
        ["JLL Partners Fund IX", "2021", "$200,000,000", "$150,000,000", "$20,000,000", "$190,000,000", "10.5%", "1.40x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_parse_currency_nycers():
    assert _parse_currency("$250,000,000") == pytest.approx(250_000_000.0)
    assert math.isnan(_parse_currency("N/A"))
    assert math.isnan(_parse_currency(None))


def test_parse_irr_nycers():
    assert _parse_irr("17.8%") == pytest.approx(0.178)
    assert math.isnan(_parse_irr("N/M"))


def test_parse_multiple_nycers():
    assert _parse_multiple("1.70x") == pytest.approx(1.70)
    assert math.isnan(_parse_multiple(""))


def test_nycers_scraper_constructs(tmp_path: Path):
    s = NYCERSScraper(output_dir=tmp_path)
    assert s.name == "nycers"
    assert s.lp_name == "NYCERS"


def test_nycers_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = NYCERSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)
