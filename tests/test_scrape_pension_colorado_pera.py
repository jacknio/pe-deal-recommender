"""Colorado PERA scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_colorado_pera import (
    ColoradoPERAScraper,
    _extract_rows_from_table,
    _parse_currency_millions,
    _parse_irr,
    _parse_multiple,
)


def test_colorado_pera_parser_extracts_known_row():
    """Fixture table mimicking Colorado PERA PE holdings format."""
    fixture = [
        ["Partnership Name", "Vintage Year", "Capital Committed ($M)", "Net IRR (%)", "Investment Multiple"],
        ["Blackstone Capital Partners IX", "2021", "100.0", "14.5%", "1.42x"],
        ["KKR Americas Fund XIII", "2019", "75.0", "18.2%", "1.87x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "Blackstone Capital Partners IX"
    assert rows[0]["vintage_year"] == 2021
    assert rows[0]["capital_committed"] == pytest.approx(100_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.145)
    assert rows[0]["investment_multiple"] == pytest.approx(1.42)
    assert rows[0]["lp_name"] == "Colorado PERA"


def test_colorado_pera_parser_skips_totals():
    fixture = [
        ["Partnership Name", "Vintage Year", "Capital Committed ($M)", "Net IRR (%)", "Investment Multiple"],
        ["Total Private Equity", "", "5100.0", "12.5%", "1.65x"],
        ["Apollo Investment Fund X", "2020", "50.0", "22.1%", "2.01x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Apollo Investment Fund X"


def test_colorado_pera_parser_handles_missing_irr():
    fixture = [
        ["Partnership Name", "Vintage Year", "Capital Committed ($M)", "Net IRR (%)", "Investment Multiple"],
        ["Early Stage Fund I", "2024", "25.0", "N/A", "N/A"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_parse_currency_millions_basic():
    assert _parse_currency_millions("100.0") == pytest.approx(100_000_000.0)
    assert _parse_currency_millions("$50.5") == pytest.approx(50_500_000.0)
    assert math.isnan(_parse_currency_millions("N/A"))
    assert math.isnan(_parse_currency_millions(None))


def test_parse_irr_basic():
    assert _parse_irr("14.5%") == pytest.approx(0.145)
    assert _parse_irr("-3.2%") == pytest.approx(-0.032)
    assert math.isnan(_parse_irr("N/M"))


def test_parse_multiple_basic():
    assert _parse_multiple("1.42x") == pytest.approx(1.42)
    assert _parse_multiple("2.0") == pytest.approx(2.0)
    assert math.isnan(_parse_multiple("N/A"))


def test_colorado_pera_scraper_constructs(tmp_path: Path):
    s = ColoradoPERAScraper(output_dir=tmp_path)
    assert s.name == "colorado_pera"
    assert s.lp_name == "Colorado PERA"


def test_colorado_pera_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = ColoradoPERAScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2010 + (i % 15) for i in range(100)],
    })
    s.contract().validate(df)  # should not raise
