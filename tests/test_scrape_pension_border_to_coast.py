"""Tests for Border to Coast Pensions Partnership scraper.

Network-free. Validates:
  * Parser extracts rows correctly from synthetic list-of-lists tables.
  * GBP → USD conversion at 1.27.
  * Series → vintage year mapping.
  * Totals rows are skipped.
  * Constructor smoke test (name, lp_name, schema compliance).
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_pension_border_to_coast import (
    BorderToCoastScraper,
    _extract_rows_from_table,
    _parse_gbp,
    _parse_irr,
    _parse_multiple,
    _GBP_TO_USD,
    _LP_NAME,
)


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------

def test_parse_gbp_absolute():
    assert _parse_gbp("£250,000,000") == pytest.approx(250_000_000.0)
    assert _parse_gbp("250000000") == pytest.approx(250_000_000.0)


def test_parse_gbp_millions_notation():
    # Values < 10,000 treated as £millions
    assert _parse_gbp("100") == pytest.approx(100_000_000.0)
    assert _parse_gbp("£75.5") == pytest.approx(75_500_000.0)


def test_parse_gbp_nan_inputs():
    assert math.isnan(_parse_gbp(None))
    assert math.isnan(_parse_gbp("N/A"))
    assert math.isnan(_parse_gbp("-"))
    assert math.isnan(_parse_gbp(""))


def test_parse_irr_percent():
    assert _parse_irr("15.6%") == pytest.approx(0.156)
    assert _parse_irr("8.5") == pytest.approx(0.085)   # value > 1 → divide by 100


def test_parse_irr_nan():
    assert math.isnan(_parse_irr("N/M"))
    assert math.isnan(_parse_irr(""))
    assert math.isnan(_parse_irr(None))


def test_parse_multiple():
    assert _parse_multiple("1.5x") == pytest.approx(1.5)
    assert _parse_multiple("2.0") == pytest.approx(2.0)
    assert math.isnan(_parse_multiple("N/M"))


# ---------------------------------------------------------------------------
# Parser-level test (synthetic table fixture)
# ---------------------------------------------------------------------------

def test_extract_rows_from_table_basic():
    """Extract PE fund rows from a synthetic Border to Coast table."""
    fixture = [
        ["Fund Name", "Series", "Committed (£m)", "Called (£m)",
         "Distributed (£m)", "NAV (£m)", "IRR", "Multiple"],
        ["Audax Private Equity VII",    "2", "72",  "54",  "10",  "72",  "14.3%", "1.52x"],
        ["AlpInvest Co-Investment IX",  "2", "120", "90",  "20",  "110", "N/M",   "N/M"],
        ["Total",                        "",  "192", "144", "30",  "182", "",      ""],
    ]
    rows = _extract_rows_from_table(fixture)

    # Total row should be skipped
    assert len(rows) == 2

    r0 = rows[0]
    assert r0["fund_name"] == "Audax Private Equity VII"
    assert r0["lp_name"] == _LP_NAME
    # Series 2 → vintage 2021
    assert r0["vintage_year"] == 2021
    # Committed £72m → USD
    assert r0["capital_committed"] == pytest.approx(72_000_000.0 * _GBP_TO_USD)
    assert r0["net_irr"] == pytest.approx(0.143)
    assert r0["investment_multiple"] == pytest.approx(1.52)

    r1 = rows[1]
    assert r1["fund_name"] == "AlpInvest Co-Investment IX"
    assert math.isnan(r1["net_irr"])
    assert math.isnan(r1["investment_multiple"])


def test_extract_rows_from_table_cash_out_plus_nav():
    """cash_out_plus_remaining_value = (distributed + NAV) * FX."""
    fixture = [
        ["Fund Name", "Vintage", "Committed (£m)", "Called", "Distributed (£m)", "NAV (£m)"],
        ["Blackstone GP Stakes III", "2021", "90", "70", "15", "100"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    expected_cofr_gbp = 15_000_000.0 + 100_000_000.0
    assert rows[0]["cash_out_plus_remaining_value"] == pytest.approx(
        expected_cofr_gbp * _GBP_TO_USD
    )


def test_extract_rows_from_table_skips_totals():
    """Rows starting with 'Total', 'Subtotal', or 'Portfolio' are skipped."""
    fixture = [
        ["Fund Name", "Series", "Committed"],
        ["Real fund", "1", "50"],
        ["Total Portfolio", "", "50"],
        ["Subtotal Series 1", "", "50"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert len(rows) == 1
    assert rows[0]["fund_name"] == "Real fund"


def test_extract_rows_from_table_empty_returns_empty():
    assert _extract_rows_from_table([]) == []
    assert _extract_rows_from_table([["Header"]]) == []


def test_extract_rows_from_table_vintage_from_year():
    """When a 4-digit year is present in vintage column, use it directly."""
    fixture = [
        ["Fund Name", "Vintage Year", "Committed"],
        ["KKR North America XIV", "2022", "200"],
    ]
    rows = _extract_rows_from_table(fixture)
    assert rows[0]["vintage_year"] == 2022


# ---------------------------------------------------------------------------
# Constructor + schema smoke tests
# ---------------------------------------------------------------------------

def test_border_to_coast_scraper_constructs(tmp_path: Path):
    s = BorderToCoastScraper(output_dir=tmp_path)
    assert s.name == "border_to_coast"
    assert s.lp_name == "Border to Coast"


def test_border_to_coast_contract_validates_synthetic(tmp_path: Path):
    s = BorderToCoastScraper(output_dir=tmp_path)
    df = pd.DataFrame({
        "fund_name": [f"Fund {i}" for i in range(20)],
        "vintage_year": [2021] * 20,
    })
    s.contract().validate(df)


def test_border_to_coast_contract_rejects_oversized(tmp_path: Path):
    s = BorderToCoastScraper(output_dir=tmp_path)
    df = pd.DataFrame({"fund_name": [f"F{i}" for i in range(300)]})
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)


def test_border_to_coast_schema_columns():
    """scrape() on empty state returns DataFrame with correct columns."""
    from unittest.mock import patch
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        s = BorderToCoastScraper(output_dir=Path(tmp))
        with patch("backend.data_pipeline.scrape_pension_border_to_coast.get",
                   side_effect=RuntimeError("no net")):
            df = s.scrape()

    expected = [
        "fund_name", "vintage_year", "capital_committed",
        "cash_in", "cash_out", "cash_out_plus_remaining_value",
        "net_irr", "investment_multiple", "lp_name",
    ]
    assert list(df.columns) == expected
    assert len(df) == 0
