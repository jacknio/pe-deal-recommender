"""Tests for OMERSAnnualReportParser — network-free.

OMERS annual reports do not contain per-fund PE schedules (asset-class aggregate
disclosure only). All tests verify the empty-DataFrame contract and the
forward-compatible parsing helpers.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_omers_annual import (
    OMERSAnnualReportParser,
    _extract_rows_from_table,
    _parse_commitment_cad_millions,
    _parse_irr,
    _parse_multiple,
    _CAD_TO_USD,
    _COLUMNS,
)


# ── Empty-DataFrame contract ───────────────────────────────────────────────────

def test_parser_run_returns_empty_dataframe(tmp_path: Path):
    """Parser.run() must return an empty DataFrame with the correct columns."""
    parser = OMERSAnnualReportParser(output_dir=tmp_path)
    parser._RAW_SUBDIR = tmp_path / "nonexistent"  # no PDFs available
    df = parser.run()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == _COLUMNS


def test_parser_columns_contract():
    """_COLUMNS must match the expected per-fund enrichment schema."""
    expected = {
        "fund_name",
        "gp_firm_name",
        "vintage_year",
        "commitment_usd_millions",
        "realized_irr",
        "realized_multiple",
    }
    assert set(_COLUMNS) == expected


def test_parser_constructs(tmp_path: Path):
    p = OMERSAnnualReportParser(output_dir=tmp_path)
    assert p.name == "omers_annual"
    assert p.lp_name == "OMERS"


def test_parser_scrape_returns_empty_when_no_raw_dir(tmp_path: Path):
    p = OMERSAnnualReportParser(output_dir=tmp_path)
    p._RAW_SUBDIR = tmp_path / "no_such_dir"
    df = p.scrape()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert set(df.columns) == set(_COLUMNS)


def test_contract_validates_empty_dataframe(tmp_path: Path):
    p = OMERSAnnualReportParser(output_dir=tmp_path)
    df = pd.DataFrame(columns=_COLUMNS)
    # Must not raise
    p.contract().validate(df)


# ── Forward-compatible table parser ───────────────────────────────────────────

def test_extract_rows_parses_valid_table():
    """_extract_rows_from_table extracts rows from a hypothetical fund table."""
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
    assert r0["gp_firm_name"] == "Apax Partners X"
    assert r0["vintage_year"] == 2020
    assert r0["commitment_usd_millions"] == pytest.approx(200.0 * _CAD_TO_USD)
    assert r0["realized_irr"] == pytest.approx(0.162)
    assert r0["realized_multiple"] == pytest.approx(1.50)

    r1 = rows[1]
    assert r1["fund_name"] == "Advent International GPE X"
    assert math.isnan(r1["realized_irr"])
    assert math.isnan(r1["realized_multiple"])


def test_extract_rows_skips_portfolio_total():
    """Rows named 'Portfolio Total' or 'Subtotal' must be skipped."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Portfolio Total", "", "5000.0", "3000.0", "800.0", "3200.0", "12.0%", "1.4x"],
        ["Carlyle Europe Partners VI", "2019", "120.0", "100.0", "30.0", "110.0", "9.8%", "1.4x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Carlyle Europe Partners VI"


def test_extract_rows_skips_rows_with_too_few_cells():
    """Rows with fewer than 8 cells are skipped (malformed table)."""
    fixture = [
        ["Fund Name", "Vintage", "Committed"],
        ["Some Fund", "2020", "100.0"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


def test_extract_rows_skips_non_integer_vintage():
    """Rows whose vintage cell cannot be parsed as int are skipped."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (CAD $M)", "Called",
         "Distributions", "NAV", "Net IRR", "TVPI"],
        ["Weird Fund", "TBD", "100.0", "50.0", "10.0", "60.0", "8.0%", "1.2x"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows == []


# ── Currency parser ────────────────────────────────────────────────────────────

def test_parse_commitment_valid():
    assert _parse_commitment_cad_millions("200.0") == pytest.approx(200.0 * _CAD_TO_USD)
    assert _parse_commitment_cad_millions("$50.5") == pytest.approx(50.5 * _CAD_TO_USD)
    assert _parse_commitment_cad_millions("1,500.0") == pytest.approx(1500.0 * _CAD_TO_USD)


def test_parse_commitment_sentinel_values():
    assert math.isnan(_parse_commitment_cad_millions("-"))
    assert math.isnan(_parse_commitment_cad_millions("N/A"))
    assert math.isnan(_parse_commitment_cad_millions("N/M"))
    assert math.isnan(_parse_commitment_cad_millions(None))
    assert math.isnan(_parse_commitment_cad_millions(""))


# ── IRR parser ────────────────────────────────────────────────────────────────

def test_parse_irr_valid():
    assert _parse_irr("16.2%") == pytest.approx(0.162)
    assert _parse_irr("-5.0%") == pytest.approx(-0.05)
    assert _parse_irr("0.0%") == pytest.approx(0.0)


def test_parse_irr_sentinel_values():
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr("N/A"))
    assert math.isnan(_parse_irr("-"))
    assert math.isnan(_parse_irr(""))
    assert math.isnan(_parse_irr(None))


# ── Multiple parser ───────────────────────────────────────────────────────────

def test_parse_multiple_valid():
    assert _parse_multiple("1.50x") == pytest.approx(1.50)
    assert _parse_multiple("2.5") == pytest.approx(2.5)
    assert _parse_multiple("1.0X") == pytest.approx(1.0)


def test_parse_multiple_sentinel_values():
    assert math.isnan(_parse_multiple("N/M"))
    assert math.isnan(_parse_multiple("N/A"))
    assert math.isnan(_parse_multiple("-"))
    assert math.isnan(_parse_multiple(None))
