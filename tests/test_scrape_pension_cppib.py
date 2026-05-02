"""Tests for CPPIB scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_cppib import (
    CPPIBScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_cppib_parser_extracts_known_row():
    """Fixture a hypothetical CPPIB PE table (forward-compatible parser)."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Blackstone Capital Partners IX", "2022", "300.0", "180.0",
         "20.0", "210.0", "14.5%", "1.28x"],
        ["KKR North America Fund XIV", "2021", "400.0", "250.0",
         "60.0", "310.0", "11.2%", "1.48x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Blackstone Capital Partners IX"
    assert r0["vintage_year"] == 2022
    # 300.0 CAD $M × 1e6 × 0.75 = 225_000_000.0 USD
    assert r0["capital_committed"] == pytest.approx(300.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.145)
    assert r0["investment_multiple"] == pytest.approx(1.28)
    assert r0["lp_name"] == "CPPIB"

    r1 = rows[1]
    assert r1["fund_name"] == "KKR North America Fund XIV"
    assert r1["vintage_year"] == 2021


def test_cppib_parser_skips_totals():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Total Portfolio", "2022", "1000.0", "600.0", "100.0", "700.0", "12.0%", "1.3x"],
        ["Subtotal Buyout", "2021", "500.0", "300.0", "50.0", "350.0", "10.0%", "1.2x"],
        ["Apollo Fund X", "2020", "200.0", "150.0", "30.0", "180.0", "9.5%", "1.4x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Apollo Fund X"


def test_cppib_parser_skips_bad_vintage():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Carlyle Partners VIII", "N/A", "150.0", "100.0", "20.0", "120.0", "8.0%", "1.2x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


def test_cppib_parser_handles_nm_irr():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Emerging Market Fund III", "2023", "100.0", "10.0", "0.0", "8.0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert math.isnan(rows[0]["net_irr"])
    assert math.isnan(rows[0]["investment_multiple"])


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_cppib_currency_cad_millions():
    assert _parse_currency_cad_millions("300.0") == pytest.approx(300.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$1,200.5") == pytest.approx(1200.5 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("N/A"))
    assert math.isnan(_parse_currency_cad_millions(None))
    assert math.isnan(_parse_currency_cad_millions("-"))


def test_cppib_irr_parser():
    assert _parse_irr("14.5%") == pytest.approx(0.145)
    assert _parse_irr("-2.1%") == pytest.approx(-0.021)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))
    assert math.isnan(_parse_irr(None))


def test_cppib_multiple_parser():
    assert _parse_multiple("1.28x") == pytest.approx(1.28)
    assert _parse_multiple("2.0") == pytest.approx(2.0)
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple(None))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_cppib_scraper_constructs(tmp_path: Path):
    s = CPPIBScraper(output_dir=tmp_path)
    assert s.name == "cppib"
    assert s.lp_name == "CPPIB"


def test_cppib_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    """Without a _raw/cppib/ dir, scrape() must return empty DataFrame with correct schema."""
    import pandas as pd
    s = CPPIBScraper(output_dir=tmp_path)
    # _RAW_SUBDIR does not exist in tmp_path context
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


def test_cppib_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = CPPIBScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)  # expected_min_rows=0 → should not raise


def test_cppib_contract_validates_synthetic(tmp_path: Path):
    import pandas as pd
    s = CPPIBScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(50)],
        "vintage_year": [2010 + (i % 15) for i in range(50)],
    })
    s.contract().validate(df)  # within [0, 500]
