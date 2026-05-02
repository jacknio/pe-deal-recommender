"""Tests for CDPQ scraper — network-free."""
from __future__ import annotations

from pathlib import Path

import math
import pytest

from backend.data_pipeline.scrape_pension_cdpq import (
    CDPQScraper,
    _extract_rows_from_table,
    _parse_currency_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
)


# ── Parser-unit tests ─────────────────────────────────────────────────────────

def test_cdpq_parser_extracts_known_row():
    """Fixture a hypothetical CDPQ PE fund table (English headers)."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called (CAD $M)",
         "Distributions (CAD $M)", "NAV (CAD $M)", "Net IRR", "TVPI"],
        ["Brookfield Capital Partners VII", "2021", "500.0", "350.0",
         "80.0", "420.0", "17.2%", "1.43x"],
        ["iNovia Capital IV", "2020", "100.0", "80.0", "20.0", "90.0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Brookfield Capital Partners VII"
    assert r0["vintage_year"] == 2021
    assert r0["capital_committed"] == pytest.approx(500.0 * 1_000_000.0 * _CAD_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.172)
    assert r0["investment_multiple"] == pytest.approx(1.43)
    assert r0["lp_name"] == "CDPQ"

    r1 = rows[1]
    assert math.isnan(r1["net_irr"])
    assert math.isnan(r1["investment_multiple"])


def test_cdpq_parser_handles_french_total_labels():
    """French 'sous-total' / 'sous total' should be filtered out."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Sous-total capital investissement", "", "10000.0", "6000.0",
         "2000.0", "6500.0", "17.0%", "1.4x"],
        ["Sous Total PE", "", "5000.0", "3000.0", "1000.0", "3200.0", "15.0%", "1.3x"],
        ["IK Partners Fund X", "2021", "200.0", "120.0", "20.0", "140.0", "10.5%", "1.33x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "IK Partners Fund X"


def test_cdpq_parser_skips_bad_vintage():
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Fonds PE III", "N/A", "100.0", "50.0", "0.0", "55.0", "N/M", "N/M"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


# ── Currency / IRR / multiple parsers ─────────────────────────────────────────

def test_cdpq_currency_cad_millions():
    assert _parse_currency_cad_millions("500.0") == pytest.approx(500.0 * 1e6 * _CAD_TO_USD)
    assert _parse_currency_cad_millions("$75.5") == pytest.approx(75.5 * 1e6 * _CAD_TO_USD)
    assert math.isnan(_parse_currency_cad_millions("N/A"))
    assert math.isnan(_parse_currency_cad_millions(None))
    assert math.isnan(_parse_currency_cad_millions("-"))


def test_cdpq_irr_parser():
    assert _parse_irr("17.2%") == pytest.approx(0.172)
    assert _parse_irr("-4.5%") == pytest.approx(-0.045)
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))
    assert math.isnan(_parse_irr(None))


def test_cdpq_multiple_parser():
    assert _parse_multiple("1.43x") == pytest.approx(1.43)
    assert _parse_multiple("1.0") == pytest.approx(1.0)
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple(None))


# ── Scraper construction ───────────────────────────────────────────────────────

def test_cdpq_scraper_constructs(tmp_path: Path):
    s = CDPQScraper(output_dir=tmp_path)
    assert s.name == "cdpq"
    assert s.lp_name == "CDPQ"


def test_cdpq_scraper_returns_empty_without_raw_dir(tmp_path: Path):
    import pandas as pd
    s = CDPQScraper(output_dir=tmp_path)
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


def test_cdpq_contract_validates_empty(tmp_path: Path):
    import pandas as pd
    s = CDPQScraper(output_dir=tmp_path)
    df = pd.DataFrame(columns=[
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ])
    s.contract().validate(df)
