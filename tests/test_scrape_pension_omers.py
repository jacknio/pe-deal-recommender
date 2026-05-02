"""Tests for OMERS scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_omers import (
    OMERSScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_omers_parser_extracts_known_row():
    """Fixture a hypothetical OMERS PE fund table."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Apax Partners X", "2020", "200.0", "160.0", "50.0", "190.0", "16.2%", "1.50x"],
        ["Advent International GPE X", "2022", "175.0", "70.0", "5.0", "80.0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Apax Partners X"
    assert r0["vintage_year"] == 2020
    assert r0["capital_committed"] == pytest.approx(200.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.162)
    assert r0["investment_multiple"] == pytest.approx(1.50)
    assert r0["lp_name"] == "OMERS"

    r1 = rows[1]
    assert r1["fund_name"] == "Advent International GPE X"
    assert math.isnan(r1["net_irr"])
    assert math.isnan(r1["investment_multiple"])


def test_omers_parser_skips_portfolio_total():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Portfolio Total", "", "5000.0", "3000.0", "800.0", "3200.0", "12.0%", "1.4x"],
        ["Carlyle Europe Partners VI", "2019", "120.0", "100.0", "30.0", "110.0", "9.8%", "1.4x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Carlyle Europe Partners VI"


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_omers_currency_cad_millions():
    assert _parse_currency_cad_millions("200.0") == pytest.approx(200.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$50.5") == pytest.approx(50.5 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("-"))
    assert math.isnan(_parse_currency_cad_millions(None))


def test_omers_irr_parser():
    assert _parse_irr("16.2%") == pytest.approx(0.162)
    assert _parse_irr("-5.0%") == pytest.approx(-0.05)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))


def test_omers_multiple_parser():
    assert _parse_multiple("1.50x") == pytest.approx(1.50)
    assert _parse_multiple("2.5") == pytest.approx(2.5)
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple(None))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_omers_scraper_constructs(tmp_path: Path):
    s = OMERSScraper(output_dir=tmp_path)
    assert s.name == "omers"
    assert s.lp_name == "OMERS"


def test_omers_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = OMERSScraper(output_dir=tmp_path)
    s._RAW_SUBDIR = tmp_path / "nonexistent"
    df = s.scrape()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    expected_cols = {
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    }
    assert set(df.columns) == expected_cols


def test_omers_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = OMERSScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
