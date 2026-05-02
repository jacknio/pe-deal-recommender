"""Tests for OTPP scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_otpp import (
    OTPPScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_otpp_parser_extracts_known_row():
    """Fixture a hypothetical OTPP PE fund table."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Vista Equity Partners Fund VIII", "2021", "250.0", "175.0",
         "40.0", "220.0", "13.8%", "1.49x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    r = rows[0]
    assert r["fund_name"] == "Vista Equity Partners Fund VIII"
    assert r["vintage_year"] == 2021
    assert r["capital_committed"] == pytest.approx(250.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r["net_irr"] == pytest.approx(0.138)
    assert r["investment_multiple"] == pytest.approx(1.49)
    assert r["lp_name"] == "OTPP"


def test_otpp_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total", "", "2000.0", "1200.0", "300.0", "1500.0", "11.0%", "1.5x"],
        ["Portfolio Total", "2020", "500.0", "300.0", "60.0", "360.0", "10.0%", "1.4x"],
        ["Warburg Pincus Private Equity XIV", "2020", "150.0", "90.0",
         "15.0", "110.0", "9.5%", "1.4x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Warburg Pincus Private Equity XIV"


def test_otpp_parser_short_rows_skipped():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)"],
        ["Apollo Fund X", "2020", "200.0"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_otpp_currency_cad_millions():
    assert _parse_currency_cad_millions("250.0") == pytest.approx(250.0 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("N/M"))
    assert math.isnan(_parse_currency_cad_millions(None))


def test_otpp_irr_parser():
    assert _parse_irr("13.8%") == pytest.approx(0.138)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(None))


def test_otpp_multiple_parser():
    assert _parse_multiple("1.49x") == pytest.approx(1.49)
    assert math.isnan(_parse_multiple("N/A"))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_otpp_scraper_constructs(tmp_path: Path):
    s = OTPPScraper(output_dir=tmp_path)
    assert s.name == "otpp"
    assert s.lp_name == "OTPP"


def test_otpp_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = OTPPScraper(output_dir=tmp_path)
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


def test_otpp_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = OTPPScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
