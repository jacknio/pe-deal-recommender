"""Tests for HOOPP scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_hoopp import (
    HOOPPScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_hoopp_parser_extracts_known_row():
    """Fixture a hypothetical HOOPP PE fund table."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Durable Capital Long Fund II", "2021", "120.0", "80.0",
         "15.0", "95.0", "12.7%", "1.38x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    r = rows[0]
    assert r["fund_name"] == "Durable Capital Long Fund II"
    assert r["vintage_year"] == 2021
    assert r["capital_committed"] == pytest.approx(120.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r["net_irr"] == pytest.approx(0.127)
    assert r["investment_multiple"] == pytest.approx(1.38)
    assert r["lp_name"] == "HOOPP"


def test_hoopp_parser_skips_portfolio_total():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Portfolio Total", "", "15000.0", "9000.0", "2000.0", "10000.0", "12.7%", "1.3x"],
        ["Framework Ventures Fund II", "2022", "50.0", "20.0", "0.0", "22.0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Framework Ventures Fund II"
    assert math.isnan(rows[0]["net_irr"])


def test_hoopp_parser_skips_rows_with_too_few_cells():
    fixture = [
        ["Fund Name", "Vintage", "Committed"],
        ["Some Fund", "2020", "100.0"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_hoopp_currency_cad_millions():
    assert _parse_currency_cad_millions("120.0") == pytest.approx(120.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$300.75") == pytest.approx(300.75 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("-"))
    assert math.isnan(_parse_currency_cad_millions(None))
    assert math.isnan(_parse_currency_cad_millions("N/A"))


def test_hoopp_irr_parser():
    assert _parse_irr("12.7%") == pytest.approx(0.127)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(None))
    assert math.isnan(_parse_irr(""))


def test_hoopp_multiple_parser():
    assert _parse_multiple("1.38x") == pytest.approx(1.38)
    assert _parse_multiple("1.0") == pytest.approx(1.0)
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple(None))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_hoopp_scraper_constructs(tmp_path: Path):
    s = HOOPPScraper(output_dir=tmp_path)
    assert s.name == "hoopp"
    assert s.lp_name == "HOOPP"


def test_hoopp_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = HOOPPScraper(output_dir=tmp_path)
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


def test_hoopp_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = HOOPPScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
