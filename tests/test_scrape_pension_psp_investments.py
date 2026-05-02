"""Tests for PSP Investments scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_psp_investments import (
    PSPInvestmentsScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_psp_investments_parser_extracts_known_row():
    """Fixture a hypothetical PSP Investments PE fund table."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Thoma Bravo Fund XV", "2022", "500.0", "300.0", "40.0", "380.0", "18.5%", "1.40x"],
        ["General Atlantic Fund", "2019", "300.0", "280.0", "120.0", "280.0", "21.3%", "1.43x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Thoma Bravo Fund XV"
    assert r0["vintage_year"] == 2022
    assert r0["capital_committed"] == pytest.approx(500.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.185)
    assert r0["investment_multiple"] == pytest.approx(1.40)
    assert r0["lp_name"] == "PSP Investments"

    r1 = rows[1]
    assert r1["fund_name"] == "General Atlantic Fund"
    assert r1["vintage_year"] == 2019


def test_psp_investments_parser_skips_subtotals():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Subtotal Private Equity", "", "3000.0", "1800.0", "400.0", "1900.0", "14.8%", "1.28x"],
        ["Silver Lake Partners VI", "2021", "350.0", "200.0", "30.0", "240.0", "16.0%", "1.35x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Silver Lake Partners VI"


def test_psp_investments_parser_negative_irr():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Distressed Fund II", "2020", "100.0", "90.0", "5.0", "60.0", "-8.5%", "0.72x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["net_irr"] == pytest.approx(-0.085)
    assert rows[0]["investment_multiple"] == pytest.approx(0.72)


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_psp_investments_currency_cad_millions():
    assert _parse_currency_cad_millions("500.0") == pytest.approx(500.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$1,500.25") == pytest.approx(1500.25 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("N/A"))
    assert math.isnan(_parse_currency_cad_millions(None))


def test_psp_investments_irr_parser():
    assert _parse_irr("18.5%") == pytest.approx(0.185)
    assert _parse_irr("-8.5%") == pytest.approx(-0.085)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(None))


def test_psp_investments_multiple_parser():
    assert _parse_multiple("1.40x") == pytest.approx(1.40)
    assert _parse_multiple("0.72") == pytest.approx(0.72)
    assert math.isnan(_parse_multiple("N/M"))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_psp_investments_scraper_constructs(tmp_path: Path):
    s = PSPInvestmentsScraper(output_dir=tmp_path)
    assert s.name == "psp_investments"
    assert s.lp_name == "PSP Investments"


def test_psp_investments_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = PSPInvestmentsScraper(output_dir=tmp_path)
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


def test_psp_investments_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = PSPInvestmentsScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
