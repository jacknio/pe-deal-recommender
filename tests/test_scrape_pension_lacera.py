"""LACERA scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_lacera import (
    LACERAScraper,
    _extract_rows_from_table,
    _parse_currency,
    _parse_irr,
    _parse_multiple,
)


def test_lacera_parser_extracts_known_row():
    """Fixture table mimicking LACERA PE investment holdings format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Ares Corporate Opportunities Fund VI", "2020", "$200,000,000", "$160,000,000", "$50,000,000", "$230,000,000", "16.8%", "1.75x"],
        ["TPG Partners IX", "2019", "$150,000,000", "$140,000,000", "$55,000,000", "$200,000,000", "19.2%", "1.82x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Ares Corporate Opportunities Fund VI"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(200_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.168)
    assert rows[0]["investment_multiple"] == pytest.approx(1.75)
    assert rows[0]["lp_name"] == "LACERA"


def test_lacera_parser_computes_cash_out_plus_rv():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["KKR Americas Fund XIII", "2019", "$300,000,000", "$270,000,000", "$95,000,000", "$380,000,000", "22.5%", "1.76x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    # cash_out_plus_rv = distributions + NAV = 95M + 380M
    assert rows[0]["cash_out_plus_remaining_value"] == pytest.approx(475_000_000.0)


def test_lacera_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Commitment", "Contributions", "Distributions", "Fair Value", "Net IRR", "TVPI"],
        ["Total Private Equity", "", "$12,000,000,000", "", "", "", "", ""],
        ["Carlyle Partners VIII", "2020", "$200,000,000", "$150,000,000", "$30,000,000", "$210,000,000", "13.5%", "1.60x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1


def test_parse_currency_lacera():
    assert _parse_currency("$200,000,000") == pytest.approx(200_000_000.0)
    assert math.isnan(_parse_currency(None))


def test_parse_irr_lacera():
    assert _parse_irr("16.8%") == pytest.approx(0.168)
    assert math.isnan(_parse_irr("N/M"))


def test_parse_multiple_lacera():
    assert _parse_multiple("1.75x") == pytest.approx(1.75)
    assert math.isnan(_parse_multiple(""))


def test_lacera_scraper_constructs(tmp_path: Path):
    s = LACERAScraper(output_dir=tmp_path)
    assert s.name == "lacera"
    assert s.lp_name == "LACERA"


def test_lacera_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = LACERAScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(150)],
        "vintage_year": [2008 + (i % 17) for i in range(150)],
    })
    s.contract().validate(df)
