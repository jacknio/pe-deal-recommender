"""Virginia VRS scraper tests — fixture-based, no network access."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.data_pipeline.scrape_pension_virginia_vrs import (
    VirginiaVRSScraper,
    _extract_rows_from_table,
)


def test_virginia_vrs_parser_extracts_known_row():
    """Fixture table mimicking VRS PE partnership schedule format."""
    fixture = [
        ["Fund Name", "Vintage Year", "Committed ($M)", "Contributions ($M)", "Distributions ($M)", "NAV ($M)", "Net IRR", "Multiple"],
        ["KKR North America Fund XIV", "2020", "300.0", "240.0", "80.0", "320.0", "17.2%", "1.67x"],
        ["Warburg Pincus Global Growth Fund XIV", "2019", "200.0", "170.0", "55.0", "240.0", "15.8%", "1.74x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2
    assert rows[0]["fund_name"] == "KKR North America Fund XIV"
    assert rows[0]["vintage_year"] == 2020
    assert rows[0]["capital_committed"] == pytest.approx(300_000_000.0)
    assert rows[0]["net_irr"] == pytest.approx(0.172)
    assert rows[0]["investment_multiple"] == pytest.approx(1.67)
    assert rows[0]["lp_name"] == "Virginia VRS"


def test_virginia_vrs_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage Year", "Committed ($M)", "Contributions ($M)", "Distributions ($M)", "NAV ($M)", "Net IRR", "Multiple"],
        ["Total Private Equity Portfolio", "", "20000.0", "", "", "", "", ""],
        ["Apollo Investment Fund X", "2021", "250.0", "200.0", "40.0", "280.0", "21.5%", "1.60x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Apollo Investment Fund X"


def test_virginia_vrs_parser_handles_missing_irr():
    fixture = [
        ["Fund Name", "Vintage Year", "Committed ($M)", "Contributions ($M)", "Distributions ($M)", "NAV ($M)", "Net IRR", "Multiple"],
        ["Co-Invest Fund 2024", "2024", "50.0", "5.0", "0.0", "5.2", "N/A", "N/A"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


def test_virginia_vrs_scraper_constructs(tmp_path: Path):
    s = VirginiaVRSScraper(output_dir=tmp_path)
    assert s.name == "virginia_vrs"
    assert s.lp_name == "Virginia VRS"


def test_virginia_vrs_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = VirginiaVRSScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(100)],
        "vintage_year": [2012 + (i % 12) for i in range(100)],
    })
    s.contract().validate(df)
